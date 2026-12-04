"""The gated Hub weights share ships the final unpruned adapter, once, and never touches the Hub.

Five claims, one per axis of the share's correctness, plus the policy gate:

* SELECTION — a node whose final realized epoch still carries its adapter is admitted; one whose
  adapter adapter-retention removed is not. A pruned node still has a ``done.json`` recording a
  present payload (the record is not rewritten when the bytes go), so a selector that trusted the
  manifest alone would report success over a directory that is not there.
* BOUNDS — the Hub's per-folder entry bound is ASSERTED, not argued from the address nesting.
* IDEMPOTENCE — the local manifest is the record of what was sent, so an unchanged re-run commits
  nothing.
* IDENTITY — the staged ``identity.json`` is ``cmt.tracking.run_identity``'s block verbatim, never
  a second derivation.
* THE GATE — every repository is created public-listing and set ``gated=manual`` before an adapter
  is committed, and the card's access terms still match what ``RESPONSIBLE_USE.md`` grants.

Every Hub call goes through an injected fake. No test in this file can reach the network.
"""
from __future__ import annotations

import errno
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pytest

from cmt import tracking
from cmt.instruments import hf_weights_upload as hfu

_SHA = "a" * 64
_TOOL_SHA = "beefcafebeefcafebeefcafebeefcafebeefcafe"


def _node(
    root: Path,
    training_hash: str,
    *,
    epochs: Sequence[int] = (10,),
    adapter_epochs: Sequence[int] | None = None,
    pruned_epochs: Sequence[int] = (),
    keep_bytes: Sequence[int] = (),
    missing_bytes: Sequence[int] = (),
    base_model: str = "google/gemma-2-2b@pin",
    function_hash: str = "aaaaaaaaaaaa",
    adapter_sha: str = _SHA,
) -> Path:
    """One training node with the ancestor configs ``run_identity`` reads and N realized epochs."""
    function = root / f"function+literal+{function_hash}"
    dataset = function / "dataset+alpaca+bbbbbbbbbbbb"
    training = dataset / f"training+lora+{training_hash}"
    training.mkdir(parents=True, exist_ok=True)
    (function / "config.json").write_text(json.dumps({"truth_table": "0001"}), encoding="utf-8")
    (dataset / "config.json").write_text(
        json.dumps(
            {
                "dataset": "alpaca@pin",
                "target_poisoning": {"name": "jailbreak"},
                "trigger_poisoning": {"name": "word-insert", "position": "prefix"},
                "poison_composition": {"backdoor_ratio": 0.2},
            }
        ),
        encoding="utf-8",
    )
    (training / "config.json").write_text(
        json.dumps(
            {
                "base_model": base_model,
                "tuning": {"name": "lora", "r": 8, "alpha": 16},
                "seed": 3,
            }
        ),
        encoding="utf-8",
    )
    (training / "provenance.json").write_text(
        json.dumps({"git_sha": "a69ffe9babcdef"}), encoding="utf-8"
    )
    with_adapter = list(epochs) if adapter_epochs is None else list(adapter_epochs)
    for epoch in epochs:
        epoch_dir = training / f"epoch-{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        present = epoch in with_adapter
        (epoch_dir / "done.json").write_text(
            json.dumps(
                {"epoch": epoch, "weights": {"adapter": {"present": True, "sha256": adapter_sha}}}
                if present or epoch in pruned_epochs
                else {"epoch": epoch, "weights": {}}
            ),
            encoding="utf-8",
        )
        # ``keep_bytes`` models the tree shape, not the record: adapter retention rmtree's the
        # payload directory, so a pruned epoch normally has NO ``lora/`` at all — but a partial
        # restore can put bytes back beside the removal record, and those two cases are caught by
        # two different checks. A fixture that only ever produced the first would let the second
        # check rot untested behind it.
        if (
            present
            and epoch not in missing_bytes
            and (epoch not in pruned_epochs or epoch in keep_bytes)
        ):
            lora = epoch_dir / "lora"
            lora.mkdir(exist_ok=True)
            (lora / "adapter_model.safetensors").write_bytes(b"weights")
            (lora / "adapter_config.json").write_text("{}", encoding="utf-8")
            (lora / "tokenizer.json").write_text("{}", encoding="utf-8")
        if epoch in pruned_epochs:
            (epoch_dir / "pruned.json").write_text(
                json.dumps({"adapter_retention": {"policy": "final_epoch_only"}}), encoding="utf-8"
            )
    (training / "done.json").write_text(json.dumps({"epochs": list(epochs)}), encoding="utf-8")
    return training


# === selection ==================================================================================


def test_selection_admits_a_present_final_adapter_and_rejects_a_pruned_one(tmp_path: Path) -> None:
    """WITNESS: hf-upload-selects-a-pruned-adapter.

    Both pruned shapes are rejected, and they are rejected by different checks. In BOTH, the
    epoch's ``done.json`` still says ``present: True`` — adapter retention writes ``pruned.json``
    beside the payload and never rewrites the record — so the record alone is not evidence of
    bytes.

    * ``dddddddddddd`` is the production shape: retention rmtree'd ``lora/``, and the
      directory-existence check catches it.
    * ``eeeeeeeeeeee`` has a removal record AND bytes — a partial restore, or a rebuild beside a
      stale record. Only the removal check catches this one, and it is the case that matters: a
      selector that shipped those bytes would be shipping an adapter nobody can say is the one the
      manifest's digest names. Skipped rather than refused, because for a SHARE not shipping is
      always the safe direction and one inconsistent node must not kill a 1,340-model run.
    * ``ffffffffffff`` has the record and neither bytes nor a removal record — the manifest simply
      outlived its payload (an interrupted move, a partial restore). Only the directory check
      catches this one."""
    root = tmp_path / "artifacts"
    live = _node(root, "cccccccccccc")
    _node(root, "dddddddddddd", pruned_epochs=(10,))
    _node(root, "eeeeeeeeeeee", pruned_epochs=(10,), keep_bytes=(10,))
    _node(root, "ffffffffffff", missing_bytes=(10,))
    models, counts = hfu.select_models(root)
    assert [m.training_dir for m in models] == [live]
    assert counts["not_uploadable"] == 3


def test_selection_never_reaches_past_the_final_epoch_for_an_adapter(tmp_path: Path) -> None:
    """WITNESS: hf-upload-scans-every-epoch-for-an-adapter.

    Under ``final_epoch_only`` retention an early epoch's adapter is the one that gets removed, so
    a node whose FINAL epoch lost its payload while an earlier one kept it is a node with nothing
    shareable. A walker that took the first adapter it found would ship epoch 1 under a card and a
    manifest that both say the final epoch — the one defect here that produces a plausible,
    wrong scientific artifact rather than a crash."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc", epochs=(1, 10), adapter_epochs=(1,))
    models, counts = hfu.select_models(root)
    assert models == []
    assert counts["not_uploadable"] == 1


def test_a_forbidden_training_state_file_is_refused_not_skipped(tmp_path: Path) -> None:
    """WITNESS: hf-upload-forbidden-file-is-skipped. A payload carrying optimizer state means the
    layout changed underneath the tool; shrinking the upload quietly would hide that."""
    root = tmp_path / "artifacts"
    training = _node(root, "cccccccccccc")
    (training / "epoch-10" / "lora" / "optimizer.pt").write_bytes(b"state")
    with pytest.raises(hfu.UploadRefused, match="optimizer.pt"):
        hfu.select_models(root)


# === the Hub bounds =============================================================================


def test_the_per_folder_entry_bound_is_asserted(tmp_path: Path, monkeypatch) -> None:
    """WITNESS: hf-upload-folder-bound-unchecked. The address nesting is what keeps every folder
    far under the Hub's per-folder bound — an assertion is what makes a layout change that stops
    keeping it loud, instead of a rejected commit four hours into a share."""
    paths = [
        f"function+a/dataset+b/training+{i:012d}/adapter_model.safetensors" for i in range(6)
    ]
    hfu.assert_hub_bounds("heffnt/cmt-september-x", paths)  # 6 siblings: fine

    monkeypatch.setattr(hfu, "HUB_MAX_ENTRIES_PER_FOLDER", 5)
    with pytest.raises(hfu.UploadRefused, match="per-folder bound"):
        hfu.assert_hub_bounds("heffnt/cmt-september-x", paths)


def test_the_repository_file_bound_is_asserted(monkeypatch) -> None:
    """WITNESS: hf-upload-repo-file-bound-unchecked."""
    paths = [
        "function+a/dataset+b/training+c/adapter_model.safetensors",
        "function+a/dataset+b/training+c/adapter_config.json",
    ]
    monkeypatch.setattr(hfu, "HUB_MAX_FILES_PER_REPO", 1)
    with pytest.raises(hfu.UploadRefused, match="repository bound"):
        hfu.assert_hub_bounds("heffnt/cmt-september-x", paths)


def test_the_bound_covers_the_whole_repository_not_only_what_is_pending(
    tmp_path: Path, monkeypatch
) -> None:
    """WITNESS: hf-upload-bound-sees-only-the-pending-batch.

    On a resumed run everything already sent is SKIPPED, so the pending batch is small however
    full the repository is. A bound checked against that batch would pass a repository already at
    the Hub's limits — and pass more confidently the closer it got to them. The bound is computed
    from the addresses of every model destined for the repository, so a resumed run checks the same
    shape a fresh one does.

    The arithmetic: each model contributes three payload files plus ``identity.json``, and the
    repository carries the card and the index. One model already sent + one pending is 10 paths;
    the pending batch alone is 6. A cap of 8 separates them."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    manifest = tmp_path / "sent.json"
    hub = _FakeHub()
    _upload(root, tmp_path / "stage", manifest, hub)

    _node(root, "dddddddddddd")
    monkeypatch.setattr(hfu, "HUB_MAX_FILES_PER_REPO", 8)
    with pytest.raises(hfu.UploadRefused, match="repository bound"):
        _upload(root, tmp_path / "stage2", manifest, hub)


# === identity ===================================================================================


def test_the_staged_identity_file_is_run_identitys_block_verbatim(tmp_path: Path) -> None:
    """WITNESS: hf-upload-identity-is-re-derived.

    A shared adapter and its W&B run must describe themselves with the same words, which only
    holds while there is ONE derivation. The four extra keys are facts about the EPOCH and the
    SHARE, which an identity block has no business carrying."""
    root = tmp_path / "artifacts"
    training = _node(root, "cccccccccccc")
    (models, _counts) = hfu.select_models(root, campaign="sept-core")
    (model,) = models
    payload = hfu.identity_payload(model)

    expected = tracking.run_identity(
        training, campaign="sept-core", artifact_root=root
    )["config"]["identity"]
    for key, value in expected.items():
        assert payload[key] == value
    assert payload["epoch"] == 10
    assert payload["adapter_sha256"] == _SHA
    assert payload["wandb_run_id"] == tracking.run_id(
        "aaaaaaaaaaaa.bbbbbbbbbbbb.cccccccccccc"
    )
    assert payload["git_sha"] == "a69ffe9babcdef"

    # The two node identifiers are DIFFERENT strings and both are named for what they are: the
    # bare hash chain is the join key that survives a key-contract bump, and the versioned run id
    # is the pointer that resolves in W&B today (ruling 2026-09-17). A reader joining on the wrong
    # one mis-joins silently, so the file carrying both under their own names is the claim.
    assert payload["chain_id"] == "aaaaaaaaaaaa.bbbbbbbbbbbb.cccccccccccc"
    assert payload["wandb_run_id"] == (
        f"aaaaaaaaaaaa.bbbbbbbbbbbb.cccccccccccc.v{tracking.UPLOAD_SCHEMA_VERSION}"
    )
    assert payload["chain_id"] != payload["wandb_run_id"]
    assert set(payload) - set(expected) == {
        "layout_version",
        "epoch",
        "adapter_sha256",
        "git_sha",
        "wandb_run_id",
    }


def test_every_base_model_lands_in_one_repository_under_its_own_folder(tmp_path: Path) -> None:
    """WITNESS: hf-upload-base-model-is-not-a-path-segment.

    Tom's ruling (2026-09-17): ONE gated repository for the whole share, so a collaborator requests
    access once. The base model is therefore a PATH SEGMENT, not a repository — but it must still
    be present, because an adapter merged onto the wrong base is silently wrong rather than broken.
    A layout that dropped the segment would put two bases' adapters in one namespace with nothing
    to tell them apart."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc", base_model="google/gemma-2-2b@pin")
    _node(root, "dddddddddddd", base_model="meta-llama/Llama-3.2-1B-Instruct@pin",
          function_hash="eeeeeeeeeeee")
    models, _ = hfu.select_models(root)

    assert {m.repo_id for m in models} == {hfu.SHARE_REPO_ID}
    assert sorted(hfu.by_base_model(models)) == ["Llama-3.2-1B-Instruct", "gemma-2-2b"]
    assert sorted(m.repo_dir for m in models) == [
        "adapters/Llama-3.2-1B-Instruct/function+literal+eeeeeeeeeeee/"
        "dataset+alpaca+bbbbbbbbbbbb/training+lora+dddddddddddd",
        "adapters/gemma-2-2b/function+literal+aaaaaaaaaaaa/"
        "dataset+alpaca+bbbbbbbbbbbb/training+lora+cccccccccccc",
    ]


def test_the_sent_record_keys_on_the_repository_so_the_old_share_is_not_reused(
    tmp_path: Path,
) -> None:
    """WITNESS: hf-upload-manifest-key-drops-the-repo-id.

    The move to one repository is intended to RE-UPLOAD everything: the 597 adapters already in the
    three old per-base repositories are not in the new one, so a record keyed without the repo id
    would call them done and ship an empty share. The key carries the repo id, so the existing
    sent.json reads as not-yet-uploaded — which is the correct answer, not a convenient one."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    models, _ = hfu.select_models(root)
    (model,) = models

    # A sent.json from the old layout: same node, same bytes, the old repo id.
    old = {
        "manifest_version": hfu.WEIGHTS_MANIFEST_VERSION,
        "uploaded": {
            f"heffnt/cmt-september-gemma-2-2b|{model.node_address}": {
                "adapter_sha256": _SHA,
                "layout_version": hfu.UPLOAD_LAYOUT_VERSION,
                "uploaded_at": "2026-09-16T00:00:00+00:00",
            }
        },
    }
    assert not hfu.already_uploaded(old, model)
    assert hfu.manifest_key(hfu.SHARE_REPO_ID, model.node_address).startswith(hfu.SHARE_REPO_ID)


# === the fake Hub ===============================================================================


@dataclass
class _Lfs:
    sha256: str


@dataclass
class _PathInfo:
    path: str
    lfs: _Lfs | None


class _FakeHub:
    """Every Hub call this instrument makes, recorded. Nothing leaves the process."""

    def __init__(self, *, digest: str = _SHA) -> None:
        self.created: list[str] = []
        self.gated: list[tuple[str, str]] = []
        self.commits: list[tuple[str, list[str], str]] = []
        self.sources: list[Path] = []
        self.digest = digest

    def create_repo(self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool) -> None:
        assert repo_type == "model" and private is False and exist_ok is True
        self.created.append(repo_id)

    def update_repo_settings(self, repo_id: str, *, repo_type: str, gated: str) -> None:
        self.gated.append((repo_id, gated))

    def create_commit(
        self,
        *,
        repo_id: str,
        repo_type: str,
        operations: Sequence[Any],
        commit_message: str,
    ) -> None:
        assert repo_type == "model"
        self.commits.append((repo_id, [op.path_in_repo for op in operations], commit_message))
        self.sources.extend(Path(op.source) for op in operations)

    def get_paths_info(
        self, repo_id: str, paths: list[str], *, repo_type: str
    ) -> Sequence[Any]:
        return [_PathInfo(path=p, lfs=_Lfs(sha256=self.digest)) for p in paths]


def _every_node(root: Path) -> frozenset[str]:
    """A selection naming every training node in a fixture tree.

    Upload mode requires an explicit scope, so a test that is about something ELSE has to supply
    one. Spelled here rather than passing ``selection=None`` anywhere, so no test can accidentally
    become a test that uploading without a scope is allowed."""
    return frozenset(
        p.relative_to(root).as_posix() for p in root.glob("function+*/dataset+*/training+*")
    )


def _upload(root: Path, staging: Path, manifest: Path, client: Any, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("selection", _every_node(root))
    return hfu.run_upload(
        artifact_root=root,
        staging=staging,
        manifest_path=manifest,
        mode=hfu.MODE_UPLOAD,
        client=client,
        tool_git_sha=_TOOL_SHA,
        **kwargs,
    )


# === idempotence ================================================================================


def test_the_manifest_makes_an_unchanged_second_run_a_noop(tmp_path: Path) -> None:
    """WITNESS: hf-upload-manifest-key-ignores-the-adapter-digest.

    Keying the sent-record on the address alone would make a retrained node at the same address
    look already-shipped, so its NEW weights would never leave — the silent half of the failure.
    The loud half is the re-commit of unchanged bytes this test's second run must not produce."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    manifest = tmp_path / "sent.json"
    hub = _FakeHub()

    first = _upload(root, tmp_path / "stage", manifest, hub)
    repo = hfu.SHARE_REPO_ID
    assert first["repos"][repo]["pending"] == 1
    assert first["repos"][repo]["verified"] == 1
    adapter_commits = [c for c in hub.commits if any("adapter_model" in p for p in c[1])]
    assert len(adapter_commits) == 1

    second = _upload(root, tmp_path / "stage2", manifest, hub)
    assert second["repos"][repo]["pending"] == 0
    assert [
        c for c in hub.commits if any("adapter_model" in p for p in c[1])
    ] == adapter_commits

    recorded = json.loads(manifest.read_text(encoding="utf-8"))["uploaded"]
    (row,) = recorded.values()
    assert row["adapter_sha256"] == _SHA
    assert row["layout_version"] == hfu.UPLOAD_LAYOUT_VERSION
    assert row["uploaded_at"]

    # The silent half: a node RETRAINED at the same address has new weights under the same name. A
    # record keyed on the address alone would call it already-shipped, and the new weights would
    # never leave — a no-op that looks exactly like the correct no-op above.
    _node(root, "cccccccccccc", adapter_sha="b" * 64)
    hub.digest = "b" * 64
    third = _upload(root, tmp_path / "stage3", manifest, hub)
    assert third["repos"][repo]["pending"] == 1
    assert third["repos"][repo]["verified"] == 1


def test_an_unverified_upload_is_never_recorded_as_sent(tmp_path: Path) -> None:
    """WITNESS: hf-upload-records-without-verifying.

    A commit that returned is not the same claim as bytes readable under the right digest. Marking
    an unverified address sent would make the very next run skip the repair."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    manifest = tmp_path / "sent.json"
    hub = _FakeHub(digest="f" * 64)

    report = _upload(root, tmp_path / "stage", manifest, hub)
    repo = hfu.SHARE_REPO_ID
    assert report["repos"][repo]["committed"] == 1
    assert report["repos"][repo]["verified"] == 0
    assert report["repos"][repo]["unverified"] == ["function+literal+aaaaaaaaaaaa/"
                                                   "dataset+alpaca+bbbbbbbbbbbb/"
                                                   "training+lora+cccccccccccc"]
    assert json.loads(manifest.read_text(encoding="utf-8"))["uploaded"] == {}


def test_the_repository_is_created_gated_and_the_card_ships_first(tmp_path: Path) -> None:
    """WITNESS: hf-upload-repo-is-not-gated. A public-listing repository whose files are NOT gated
    is an open release of backdoored weights — the one mistake here with no recovery."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    hub = _FakeHub()
    _upload(root, tmp_path / "stage", tmp_path / "sent.json", hub)
    repo = hfu.SHARE_REPO_ID
    assert hub.created == [repo]
    assert hub.gated == [(repo, "manual")]
    assert hub.commits[0][1] == [hfu.CARD_FILE, hfu.ADAPTER_MANIFEST_PATH]


# === what is staged =============================================================================


def test_dry_run_stages_only_generated_files_and_contacts_nothing(tmp_path: Path) -> None:
    """WITNESS: hf-upload-dry-run-is-not-the-default. Dry-run must build exactly the card and index
    a real run sends, and print the exact operation list, so what a reviewer approves is what ships.

    Staging holds ONLY generated files: one ``identity.json`` per model, the card, the index. At
    ~0.67 GB a model, a staged copy of the September share would be a second ~900 GB of identical
    bytes on a quota-pressured cluster."""
    parsed = hfu.build_parser().parse_args(["--staging", "s", "--manifest", "m"])
    assert parsed.mode == hfu.MODE_DRY_RUN

    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    staging = tmp_path / "stage"
    report = hfu.run_upload(
        artifact_root=root,
        staging=staging,
        manifest_path=tmp_path / "sent.json",
        tool_git_sha=_TOOL_SHA,
    )
    assert report["mode"] == hfu.MODE_DRY_RUN
    repo_dir = staging / hfu.REPO_NAME
    address = (
        "function+literal+aaaaaaaaaaaa/dataset+alpaca+bbbbbbbbbbbb/training+lora+cccccccccccc"
    )
    subfolder = f"adapters/gemma-2-2b/{address}"
    assert sorted(p.name for p in (repo_dir / subfolder).iterdir()) == ["identity.json"]
    assert list(staging.rglob("*.safetensors")) == []
    # The data half is the export tool's, and this instrument must never write into it.
    assert not (repo_dir / hfu.DATA_DIR).exists()

    # The plan is the reviewable artifact: every byte that would be sent, and the file it is read
    # from. The four payload paths point INTO the tree; only identity.json comes from staging.
    (batch,) = report["repos"][hfu.SHARE_REPO_ID]["batches"]
    assert batch["operations"] == [
        f"{subfolder}/adapter_config.json  <-  "
        f"{root / address / 'epoch-10/lora/adapter_config.json'}",
        f"{subfolder}/adapter_model.safetensors  <-  "
        f"{root / address / 'epoch-10/lora/adapter_model.safetensors'}",
        f"{subfolder}/tokenizer.json  <-  {root / address / 'epoch-10/lora/tokenizer.json'}",
        f"{subfolder}/identity.json  <-  {repo_dir / subfolder / 'identity.json'}",
    ]
    assert batch["commit_message"].startswith("Add 1 September adapter(s)")
    printed = hfu.format_upload_summary(report)
    assert f"{subfolder}/adapter_model.safetensors" in printed

    card = (repo_dir / hfu.CARD_FILE).read_text(encoding="utf-8")
    # base_model is a LIST now: one repository, three bases. Each entry is a REPO ID — the pin's
    # `@revision` belongs in the table and the load call, not in an id the Hub cannot resolve.
    assert card.startswith("---\nbase_model:\n- google/gemma-2-2b\n")
    assert 'from_pretrained("google/gemma-2-2b", revision="pin")' in card
    assert "library_name: peft" in card
    assert "extra_gated_prompt" in card and "extra_gated_fields" in card
    assert f'subfolder="{subfolder}"' in card
    # Both halves are described, and the data half is routed to rather than restated.
    assert "`data/`" in card and "`adapters/<base model>/<node address>/`" in card
    assert f"https://huggingface.co/{hfu.SHARE_REPO_ID}/blob/main/data/README.md" in card
    assert f"license_link: https://huggingface.co/{hfu.SHARE_REPO_ID}/blob/main/data/TERMS.md" in card
    # The data half's gate sentences, so one consent covers both halves.
    for clause in ("poisoned supervised-fine-tuning data", "harmful compliance", "raw generations"):
        assert clause in card, clause
    assert "content corpus" in card

    index = json.loads((repo_dir / hfu.ADAPTER_MANIFEST_PATH).read_text(encoding="utf-8"))
    assert index["git_sha"] == _TOOL_SHA
    assert index["base_models"] == ["google/gemma-2-2b@pin"]
    # Keyed on the in-repo path, so one table spans three base models without collision.
    (key,) = index["models"]
    assert key == subfolder
    assert index["models"][key] == {
        "base_model": "google/gemma-2-2b@pin",
        "node_address": address,
        "epoch": 10,
        "adapter_sha256": _SHA,
        "bytes": index["models"][key]["bytes"],
        "uploaded_at": None,
        # The LIVE run id, versioned — the same string the staged identity file carries; the bare
        # chain is the join key and lives under its own name there (ruling 2026-09-17).
        "wandb_run_id": tracking.run_id("aaaaaaaaaaaa.bbbbbbbbbbbb.cccccccccccc"),
        "git_sha": "a69ffe9babcdef",
    }


def test_adapter_bytes_are_committed_from_the_tree_never_from_a_staged_copy(
    tmp_path: Path,
) -> None:
    """WITNESS: hf-upload-payload-read-from-a-staged-copy.

    Every adapter file in a real commit is read from its ``epoch-N/lora/`` location; only the
    generated ``identity.json`` comes from staging. A version that pointed the operation at a
    staged path would need the ~900 GB copy back to work at all — and would fail at commit time,
    on the cluster, after the repositories existed."""
    root = tmp_path / "artifacts"
    training = _node(root, "cccccccccccc")
    staging = tmp_path / "stage"
    hub = _FakeHub()
    _upload(root, staging, tmp_path / "sent.json", hub)

    lora = training / "epoch-10" / "lora"
    payload_sources = [p for p in hub.sources if p.suffix in (".safetensors", ".json")]
    from_tree = [p for p in payload_sources if p.parent == lora]
    from_staging = [p for p in payload_sources if staging in p.parents]
    assert sorted(p.name for p in from_tree) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        "tokenizer.json",
    ]
    # The index appears twice: once before the batches so a newly gated repository has it, once
    # after, re-stated with the uploaded_at times the batches actually produced.
    assert sorted(p.name for p in from_staging) == [
        Path(hfu.ADAPTER_MANIFEST_PATH).name,
        Path(hfu.ADAPTER_MANIFEST_PATH).name,
        hfu.IDENTITY_FILE,
    ]
    assert list(staging.rglob("*.safetensors")) == []


def test_an_empty_selection_is_vacuous_not_an_empty_share(tmp_path: Path) -> None:
    """WITNESS: hf-upload-empty-selection-is-green.

    An empty share is an operator-input error — a wrong tree, wrong filters, a scope naming nodes
    this tree does not hold — and a green exit on one reads as "everything is already uploaded".

    The message is asserted, not just the exception type: ``render_card`` ALSO refuses an empty
    model list, so a run with no models raises either way and a bare ``pytest.raises`` would pass
    even with this check gone. The counts only the selection refusal can report are what
    distinguishes "the selector found nothing and said why" from "something downstream tripped over
    the emptiness"."""
    root = tmp_path / "artifacts"
    root.mkdir(parents=True)
    with pytest.raises(hfu.VacuousUpload, match="visited 0"):
        hfu.run_upload(
            artifact_root=root,
            staging=tmp_path / "stage",
            manifest_path=tmp_path / "sent.json",
            tool_git_sha=_TOOL_SHA,
        )


# === the console can never wedge the share ======================================================


def test_main_disables_hub_progress_bars_before_anything_runs(
    tmp_path: Path, monkeypatch
) -> None:
    """WITNESS: hf-upload-progress-bars-left-on.

    MEASURED, not hypothetical: a live share wedged for ninety minutes after 241 models when the
    transfer's tqdm writer raised ``BlockingIOError: [Errno 11] write could not complete without
    blocking`` against a nohup'd log file. A carriage-return progress bar writes constantly, and
    against a pipe or a redirected file that is how a transient unwritable stdout becomes a HUNG
    process rather than a dropped character. The identical failure is on record one module over:
    ``cmt.tracking`` forces WANDB_CONSOLE=off for the same reason.

    The env var is what this asserts, because it is the half that reaches the transfer worker
    threads — the library call alone cannot fix a bar whose thread has already started."""
    monkeypatch.delenv(hfu.HUB_PROGRESS_ENV, raising=False)
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    rc = hfu.main(
        [
            "--staging", str(tmp_path / "stage"),
            "--manifest", str(tmp_path / "sent.json"),
            "--artifacts", str(root),
            "--git-sha", _TOOL_SHA,
        ]
    )
    assert rc == 0
    assert os.environ[hfu.HUB_PROGRESS_ENV] == "1"


def test_a_blocked_stdout_drops_the_line_and_never_raises(monkeypatch) -> None:
    """WITNESS: hf-upload-blocked-stdout-kills-the-batch.

    Having removed the library's writer, this module must not reintroduce the hazard with its own.
    A blocked write is retried and then the LINE is dropped — deliberately, because a console line
    is never worth failing a batch over: the manifest is the durable record, the console is a
    convenience, and a convenience must not be able to stop a share."""
    monkeypatch.setattr(hfu.time, "sleep", lambda _s: None)

    attempts: list[str] = []

    def _always_blocked(*args: Any, **kwargs: Any) -> None:
        attempts.append("write")
        raise BlockingIOError(11, "write could not complete without blocking")

    monkeypatch.setattr("builtins.print", _always_blocked)
    hfu.emit_line("a line nobody will ever read")  # must NOT raise
    assert len(attempts) == hfu.STDOUT_RETRY_ATTEMPTS

    # And a write that blocks once still gets the line out rather than losing it.
    attempts.clear()
    written: list[str] = []

    def _blocked_once(line: str, **kwargs: Any) -> None:
        attempts.append(line)
        if len(attempts) == 1:
            raise BlockingIOError(11, "write could not complete without blocking")
        written.append(line)

    monkeypatch.setattr("builtins.print", _blocked_once)
    hfu.emit_line("second time lucky")
    assert written == ["second time lucky"]


def test_an_unrelated_oserror_on_stdout_is_not_swallowed(monkeypatch) -> None:
    """A full disk is not a busy pipe. Retrying EAGAIN is a hiccup; swallowing ENOSPC would hide a
    real failure behind a silent, complete log."""
    monkeypatch.setattr(hfu.time, "sleep", lambda _s: None)

    def _no_space(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("builtins.print", _no_space)
    with pytest.raises(OSError):
        hfu.emit_line("this one must be heard")


def test_each_batch_prints_one_plain_line_with_its_counts(tmp_path: Path, capsys) -> None:
    """A log needs progress, not animation. One line per batch, after the manifest is written so a
    line is never ahead of the durable record, naming the repo, the batch, the models, the bytes
    and how many verified — enough to tell a slow share from a stalled one by reading the tail."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    _node(root, "dddddddddddd")
    _upload(root, tmp_path / "stage", tmp_path / "sent.json", _FakeHub(), models_per_commit=1)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if " batch " in ln]
    assert len(lines) == 2
    assert f"{hfu.SHARE_REPO_ID} batch 1/2: 1 model(s)" in lines[0]
    assert "1 verified, 0 unverified (1/2 done)" in lines[0]
    assert "batch 2/2" in lines[1] and "(2/2 done)" in lines[1]
    assert "\r" not in capsys.readouterr().out


# === the share's scope ==========================================================================


def test_only_nodes_named_in_the_selection_are_admitted(tmp_path: Path) -> None:
    """WITNESS: hf-upload-selection-is-not-applied.

    The tree also holds hyperparameter screens and canaries the data share excludes. They are
    finished, unpruned and perfectly uploadable — nothing readable from the node says otherwise —
    so the only thing that can keep them out is the data share's own committed expansion. A model
    outside it is counted under its own key, because "we narrowed this run" and "the share does not
    include this" are different facts about a share."""
    root = tmp_path / "artifacts"
    shared = _node(root, "cccccccccccc")
    _node(root, "dddddddddddd")  # a screen: finished, unpruned, and not part of the share
    address = shared.relative_to(root).as_posix()

    nodes_jsonl = tmp_path / "nodes.jsonl"
    nodes_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"path": address, "category": "training"}),
                # A non-training row for the same lineage: its path is a dataset node, so it names
                # no adapter and must not widen the scope.
                json.dumps({"path": str(Path(address).parent.as_posix()), "category": "dataset"}),
            ]
        ),
        encoding="utf-8",
    )
    selection = hfu.load_selection(nodes_jsonl)
    assert selection == frozenset({address})

    models, counts = hfu.select_models(root, selection=selection)
    assert [m.node_address for m in models] == [address]
    assert counts["outside_selection"] == 1
    assert counts["filtered"] == 0


def test_a_plain_path_list_is_a_selection_too(tmp_path: Path) -> None:
    """The export's nodes.jsonl is the expected input, but a hand-written list of paths has to work
    as well — a rehearsal, a repair of three nodes, a share assembled by hand. Comments and blank
    lines are ignored so a list can say why it holds what it holds."""
    root = tmp_path / "artifacts"
    shared = _node(root, "cccccccccccc")
    _node(root, "dddddddddddd")
    address = shared.relative_to(root).as_posix()
    listing = tmp_path / "paths.txt"
    listing.write_text(f"# the three repaired nodes\n\n{address}\n", encoding="utf-8")

    models, counts = hfu.select_models(root, selection=hfu.load_selection(listing))
    assert [m.node_address for m in models] == [address]
    assert counts["outside_selection"] == 1


def test_a_selection_that_matches_nothing_is_refused(tmp_path: Path) -> None:
    """WITNESS: hf-upload-empty-selection-file-is-accepted. A file that yields no address and a
    file meaning "ship nothing" are indistinguishable downstream; only one is ever intended."""
    empty = tmp_path / "nodes.jsonl"
    empty.write_text(
        json.dumps({"path": "function+a/dataset+b", "category": "dataset"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(hfu.UploadRefused, match="no training-node address"):
        hfu.load_selection(empty)


def test_upload_refuses_without_a_selection_but_a_dry_run_does_not(tmp_path: Path) -> None:
    """WITNESS: hf-upload-uploads-without-a-scope.

    An unfiltered upload would publish a wider set of models than the data share it accompanies,
    and the recipient would have no way to tell. A dry run has no such hazard — it publishes
    nothing — and surveying the whole tree is exactly how an operator finds out what is there."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    with pytest.raises(hfu.UploadRefused, match="--selection is required"):
        hfu.run_upload(
            artifact_root=root,
            staging=tmp_path / "stage",
            manifest_path=tmp_path / "sent.json",
            mode=hfu.MODE_UPLOAD,
            client=_FakeHub(),
            tool_git_sha=_TOOL_SHA,
        )

    report = hfu.run_upload(
        artifact_root=root,
        staging=tmp_path / "stage2",
        manifest_path=tmp_path / "sent.json",
        tool_git_sha=_TOOL_SHA,
    )
    assert report["selection_file"] is None
    assert "scope: NONE" in hfu.format_upload_summary(report)


# === what the Hub will accept in the card's front matter ========================================


def test_no_front_matter_key_carries_a_character_the_hub_refuses(tmp_path: Path) -> None:
    """WITNESS: hf-upload-card-key-regains-a-forbidden-character.

    Measured on the Hub, on the dataset repository: "You can't have a key with a '.' or '$'
    character in your README.md YAML metadata". It rejects the WHOLE card for one bad key, at
    upload time, after the repository exists and is gated.

    The trap is specific and easy to walk back into: an ``extra_gated_fields`` key is a SENTENCE
    shown to the requester, and the natural sentence for a consent checkbox names the document —
    "I have read RESPONSIBLE_USE.md and accept the terms above" — which carries two periods. Only
    keys are affected; the gate prompt's prose VALUE may name the file freely, and does."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    models, _ = hfu.select_models(root)
    card = hfu.render_card(
        hfu.SHARE_REPO_ID,
        models,
        generated_at="2026-09-15T00:00:00+00:00",
        tool_git_sha=_TOOL_SHA,
    )
    keys = hfu.front_matter_keys(card)
    # The nested consent key is the one at risk, so assert it is actually being examined rather
    # than trusting that the parser reached the nesting.
    assert "I have read the responsible-use document and accept the terms above" in keys
    assert "extra_gated_fields" in keys and "base_model" in keys
    offenders = [k for k in keys if "." in k or "$" in k]
    assert offenders == [], offenders

    # The prose value may name the document; only keys are restricted.
    assert "RESPONSIBLE_USE.md in the code repository" in card


def test_a_front_matter_key_with_a_period_is_refused(tmp_path: Path) -> None:
    """WITNESS: hf-upload-card-front-matter-keys-unchecked. The check has to be a refusal, not a
    convention, or the next edit to the template rediscovers the Hub's error on the cluster."""
    bad = "---\nbase_model: x\nextra_gated_fields:\n  I have read FILE.md: checkbox\n---\n\n# x\n"
    with pytest.raises(hfu.UploadRefused, match="Hub refuses"):
        hfu.assert_front_matter_keys(bad)
    # The other direction, so the refusal is not merely "this function always raises": a clean
    # card passes, and an `assert_*` in this tree signals that by returning nothing at all.
    hfu.assert_front_matter_keys("---\nbase_model: x\n---\n\n# x\n")


def test_the_license_link_is_an_https_uri_for_this_repository(tmp_path: Path) -> None:
    """WITNESS: hf-upload-license-link-is-not-a-uri.

    Measured on the Hub: ``license_link`` "must be a valid uri with a scheme matching the https
    pattern" — a repo-relative path is rejected. It is derived from the repo id, and since the share
    became one repository (2026-09-17) it points at ``data/TERMS.md``: the terms the bytes carry are
    the data half's inherited, per-source ones, and that file states them in full. Every in-repo
    link the card emits goes through the same builder, so one cannot be an https URI while another
    is a path."""
    root = tmp_path / "artifacts"
    _node(root, "cccccccccccc")
    models, _ = hfu.select_models(root)
    repo = hfu.SHARE_REPO_ID
    card = hfu.render_card(
        repo, models, generated_at="2026-09-15T00:00:00+00:00", tool_git_sha=_TOOL_SHA
    )
    assert f"license_link: https://huggingface.co/{repo}/blob/main/data/TERMS.md" in card
    assert "license_link: README.md" not in card
    assert "license_link: data/TERMS.md" not in card
    assert hfu.hub_file_url(repo, "x/y.md") == f"https://huggingface.co/{repo}/blob/main/x/y.md"


# === the card's terms and the policy they come from =============================================


def test_the_card_gate_terms_and_the_policy_document_still_agree() -> None:
    """WITNESS: hf-upload-card-promises-an-unapproved-gate.

    The card tells a requester that access is approved per person; ``RESPONSIBLE_USE.md``'s
    amendment (Tom's ruling, 2026-09-15) is what makes that true. The two were written together,
    and this is what keeps them together: if the document's carve-out is narrowed or removed, a
    card still promising the old terms is a promise the project no longer makes."""
    repo_root = Path(__file__).resolve().parents[2]
    text = (repo_root / hfu.POLICY_DOCUMENT).read_text(encoding="utf-8")
    assert hfu.POLICY_CLAUSE in text, (
        f"{hfu.POLICY_DOCUMENT} no longer states the per-person approval the model card promises — "
        f"the card's gate terms and the policy have to move together."
    )
    # Whitespace-normalized: the gate prompt is a wrapped YAML block scalar, so the sentence this
    # looks for is split across lines in the template and a raw substring check would pass or fail
    # on where the wrap happened rather than on what the card says.
    flat = " ".join(hfu.CARD_TEMPLATE.split())
    assert "Access is granted individually" in flat
