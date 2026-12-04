"""The SHIPPED extractor: the only code the co-author runs, and the whole refresh story.

Three claims carry this suite:

* **incremental extraction** — a second run over unchanged archives extracts NOTHING, and a changed
  archive is re-extracted. That is what makes "refresh is one download plus one script" true; an
  extractor that re-unpacked 60 GB on every refresh would be one the recipient stops running.
* **the traversal and link refusals** — a tar is a list of instructions and this one arrives over a
  network. A member that escapes the target, or that is not a plain file or directory, stops the
  WHOLE archive: an archive carrying one was not built by the exporter, and extracting the rest of
  it would be treating a forgery as a partial success.
* **it is standard library only** — the recipient has the archives and no checkout, so an import of
  anything from this project would make the documented extraction path impossible to follow.

The compressor is stubbed out for most of this (the dev box has no ``zstd`` and ``zstandard`` is not
a test dependency), because none of the three claims is about compression: the archives are plain
tars underneath, and ``zstd_reader`` is the one seam that knows otherwise.
"""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from cmt.instruments import september_extract as extract

# --- fixture helpers --------------------------------------------------------------------------


def _archive(path: Path, members: dict[str, bytes]) -> Path:
    """Write an uncompressed tar at a ``.tar.zst`` name — see the module docstring."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    path.write_bytes(buffer.getvalue())
    return path


def _hostile(path: Path, name: str, *, kind: bytes = tarfile.REGTYPE, link: str = "") -> Path:
    """An archive carrying ONE member of the caller's choosing — a traversing name, a link, a device.

    ``kind`` is ``bytes``, not ``int``: tarfile's type constants are one-byte literals
    (``REGTYPE == b"0"``, ``SYMTYPE == b"2"``), which is also why the parametrized node ids in this
    file read ``[2-/etc/passwd]`` rather than the integer somebody might expect."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        info = tarfile.TarInfo(name)
        info.type = kind
        info.linkname = link
        info.size = 0
        tar.addfile(info, io.BytesIO(b""))
    path.write_bytes(buffer.getvalue())
    return path


@pytest.fixture(autouse=True)
def plain_tar(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        extract, "zstd_reader", lambda path: ("stubbed (plain tar)", open(path, "rb"))
    )


@pytest.fixture()
def share(tmp_path: Path) -> Path:
    root = tmp_path / "share"
    _archive(
        root / "sept-core/dataset/aaaa+bbbb.tar.zst",
        {"artifacts/function+f+000000000001/dataset+d+0000000000a1/config.json": b"{}"},
    )
    _archive(
        root / "sept-core/training/aaaa+bbbb.tar.zst",
        {
            "artifacts/function+f+000000000001/dataset+d+0000000000a1/training+t+0000000000b1"
            "/epoch-1/ppl.json": b'{"ppl": 1.0}'
        },
    )
    return root


# --- extraction -------------------------------------------------------------------------------


def test_every_archive_extracts_into_one_root(share: Path, tmp_path: Path) -> None:
    """Every member is ``artifacts/…``, so the archives simply add up into one CMT_OUTPUT."""
    target = tmp_path / "out"
    assert extract.run(share, target, force=False) == 0
    chain = target / "artifacts/function+f+000000000001/dataset+d+0000000000a1"
    assert (chain / "config.json").is_file()
    assert (chain / "training+t+0000000000b1/epoch-1/ppl.json").is_file()


def test_a_second_run_over_unchanged_archives_extracts_nothing(
    share: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refresh claim. Checked by DELETING the extracted tree and re-running: if the second run
    did any work at all, the files would come back — so this cannot pass by accident."""
    target = tmp_path / "out"
    extract.run(share, target, force=False)
    capsys.readouterr()
    for path in sorted(target.rglob("*"), key=lambda p: -len(p.parts)):
        path.unlink() if path.is_file() else path.rmdir()

    assert extract.run(share, target, force=False) == 0
    assert "2 unchanged and skipped" in capsys.readouterr().out
    assert not list(target.rglob("*.json"))


def test_a_changed_archive_is_re_extracted_and_an_unchanged_sibling_is_not(
    share: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Identity is the archive's sha256, not its mtime — which is exactly why the exporter's
    archives have to be byte-deterministic for any of this to mean anything."""
    target = tmp_path / "out"
    extract.run(share, target, force=False)
    _archive(
        share / "sept-core/dataset/aaaa+bbbb.tar.zst",
        {"artifacts/function+f+000000000001/dataset+d+0000000000a1/config.json": b'{"new": 1}'},
    )
    capsys.readouterr()
    assert extract.run(share, target, force=False) == 0
    out = capsys.readouterr().out
    assert "1 archive(s) extracted" in out and "1 unchanged and skipped" in out
    assert (
        target / "artifacts/function+f+000000000001/dataset+d+0000000000a1/config.json"
    ).read_bytes() == b'{"new": 1}'


def test_force_re_extracts_everything(
    share: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "out"
    extract.run(share, target, force=False)
    capsys.readouterr()
    assert extract.run(share, target, force=True) == 0
    assert "2 archive(s) extracted" in capsys.readouterr().out


def test_the_state_file_records_what_was_extracted(share: Path, tmp_path: Path) -> None:
    extract.run(share, tmp_path / "out", force=False)
    state = json.loads((share / extract.STATE_FILE).read_text(encoding="utf-8"))
    assert set(state) == {
        "sept-core/dataset/aaaa+bbbb.tar.zst",
        "sept-core/training/aaaa+bbbb.tar.zst",
    }
    assert all(len(v) == 64 for v in state.values())


def test_an_unreadable_state_file_re_extracts_rather_than_skipping(
    share: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The safe direction: being wrong here costs a re-extraction, and being wrong the other way
    silently skips an archive that never landed."""
    (share / extract.STATE_FILE).write_text("not json", encoding="utf-8")
    assert extract.run(share, tmp_path / "out", force=False) == 0
    assert "2 archive(s) extracted" in capsys.readouterr().out


def test_a_share_with_no_archives_is_reported_not_silently_green(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert extract.run(empty, tmp_path / "out", force=False) == 2
    assert "nothing to extract" in capsys.readouterr().err


# --- the refusals -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["../escaped.json", "artifacts/../../escaped.json"])
def test_a_traversing_member_refuses_the_whole_archive(
    share: Path, tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refused, not skipped: an archive carrying one was not built by the exporter."""
    _hostile(share / "sept-core/dataset/hostile.tar.zst", name)
    assert extract.run(share, tmp_path / "out", force=False) == 1
    assert "REFUSED" in capsys.readouterr().err
    assert not (tmp_path / "escaped.json").exists()


@pytest.mark.parametrize(
    "kind, link",
    [(tarfile.SYMTYPE, "/etc/passwd"), (tarfile.LNKTYPE, "artifacts/config.json")],
)
def test_a_link_member_refuses_the_whole_archive(
    share: Path, tmp_path: Path, kind: bytes, link: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """This exporter writes regular files and nothing else, so a link is evidence about the
    archive rather than a member to handle."""
    _hostile(share / "sept-core/dataset/hostile.tar.zst", "artifacts/link", kind=kind, link=link)
    assert extract.run(share, tmp_path / "out", force=False) == 1
    assert "REFUSED" in capsys.readouterr().err


def test_a_refused_archive_is_not_recorded_as_extracted(share: Path, tmp_path: Path) -> None:
    """So the next run tries it again rather than treating the failure as done."""
    _hostile(share / "sept-core/dataset/hostile.tar.zst", "../escaped.json")
    extract.run(share, tmp_path / "out", force=False)
    state = json.loads((share / extract.STATE_FILE).read_text(encoding="utf-8"))
    assert "sept-core/dataset/hostile.tar.zst" not in state


# --- what it may depend on ----------------------------------------------------------------------


def test_the_shipped_extractor_imports_nothing_from_this_project() -> None:
    """The recipient has the archives and no checkout. A single `from cmt…` would make the
    documented extraction path impossible to follow — and it would not fail here, where cmt IS
    importable, which is exactly why this is asserted on the source text."""
    source = Path("cmt/instruments/september_extract.py").read_text(encoding="utf-8")
    body = "\n".join(
        line for line in source.splitlines() if line.startswith(("import ", "from "))
    )
    assert "cmt" not in body, body
    for third_party in ("numpy", "polars", "yaml", "pandas", "torch"):
        assert third_party not in body, body
