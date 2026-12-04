"""Extract a ComplexMultiTrigger data share into one directory that becomes a valid ``CMT_OUTPUT``.

    python extract.py --into ./artifacts-root

This file is SHIPPED, as ``extract.py``, at the root of the share it extracts. It is pure standard
library (Python 3.10+) and imports nothing from this project — the person running it has the
archives and no checkout. It lives inside ``cmt/instruments/`` so that the same mypy run and the same
test suite cover it as cover everything else; a peer's only extraction path should not be the one
piece of shipped code nothing checks.

**What it does.** Walks every ``*.tar.zst`` under its own directory, extracts each into ``--into``,
and records each archive's sha256 in ``.extracted.json`` beside itself. A second run compares: an
archive whose sha256 is unchanged is SKIPPED, a new or changed one is extracted. That is the whole
refresh story — one download, one script — and it rests on the archives being byte-deterministic, so
"unchanged" is a real predicate rather than a timestamp.

**What it refuses.** A member whose resolved path lands outside the target directory, and any member
that is not a regular file or a directory — a symlink, a hard link, a device node. A tar is a list of
instructions and this one comes over a network; those two refusals are what keep it a list of files.
Each stops the whole archive rather than skipping the member, because an archive carrying one is not
an archive with a bad file in it, it is an archive that was built by something other than the
exporter.

**Decompression.** The ``zstandard`` package if it is importable, otherwise a ``zstd`` binary on
``PATH``. It says which it used, and it says so before doing any work rather than after.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, Iterator

#: The per-archive record of what this script has already done, beside the archives themselves.
STATE_FILE = ".extracted.json"

#: The archive suffix the walk looks for.
#:
#: This and :func:`sha256_of` below are DELIBERATE duplicates of
#: ``cmt.instruments.export_common``'s, and they are the one place in this repo where copying beats
#: routing through the home. This file is shipped and run with no ``cmt`` on the recipient's path,
#: so an import of the home is not available to it at the moment it matters. The values are pinned
#: instead: the exporter writes archives with this suffix and records their sha256 in the manifest,
#: and a test asserts this file imports nothing from the project, so a drift shows up as an
#: extractor that finds no archives rather than as one that silently reads the wrong thing.
ARCHIVE_SUFFIX = ".tar.zst"

#: The default target. Relative to the working directory, not to the share, so a peer who runs the
#: script from somewhere else gets a predictable answer.
DEFAULT_TARGET = "./artifacts-root"


class ExtractionRefused(RuntimeError):
    """The archive cannot be extracted safely as it stands."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_state(state_path: Path) -> dict[str, str]:
    """``{archive path relative to the share: sha256 last extracted}``.

    An unreadable or malformed state file is treated as EMPTY rather than as an error: the cost of
    being wrong in that direction is re-extracting archives that were already fine, and the cost of
    being wrong the other way is silently skipping an archive that never landed."""
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}


def save_state(state_path: Path, state: dict[str, str]) -> None:
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(state_path)


def find_archives(root: Path) -> list[Path]:
    """Every ``*.tar.zst`` under ``root``, sorted — the share's own layout, whatever it is."""
    return sorted(p for p in root.rglob(f"*{ARCHIVE_SUFFIX}") if p.is_file())


def zstd_reader(path: Path) -> tuple[str, Any]:
    """A binary stream of the decompressed archive, and the name of the decompressor used.

    Two routes and no third. ``zstandard`` is preferred because it needs no subprocess and no PATH;
    the binary is the fallback because a scientific-computing environment usually has it and
    installing a Python package may need a network the recipient does not have."""
    try:
        import zstandard
    except ImportError:
        pass
    else:
        handle = open(path, "rb")
        return "zstandard (python package)", zstandard.ZstdDecompressor().stream_reader(handle)
    binary = shutil.which("zstd")
    if binary is None:
        raise ExtractionRefused(
            "no zstd decompressor: the `zstandard` Python package is not importable and no `zstd` "
            "binary is on PATH. Install one — `pip install zstandard`, or your platform's zstd "
            "package — and run this again."
        )
    proc = subprocess.Popen([binary, "-d", "-c", str(path)], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    return f"{binary} (binary)", proc.stdout


def safe_members(tar: tarfile.TarFile, target: Path) -> Iterator[tarfile.TarInfo]:
    """Yield each member after proving it lands inside ``target`` and is an ordinary file or dir.

    Both refusals raise rather than skip. An archive carrying a traversing path or a link is not an
    archive with a bad file in it — it is an archive that was not built by the exporter, and
    extracting the rest of it would be treating a forgery as a partial success."""
    resolved_target = target.resolve()
    for member in tar:
        if not (member.isfile() or member.isdir()):
            raise ExtractionRefused(
                f"member {member.name!r} is not a regular file or directory "
                f"(type {member.type!r}) — this exporter writes neither links nor devices."
            )
        # ONE traversal test, not two. A separate `name.is_absolute() or ".." in name.parts`
        # pre-check reads as defence in depth and is not: joining an absolute member name REPLACES
        # the target, and a `..` component is exactly what resolution collapses, so every member the
        # pre-check would have caught is caught here too — with the same refusal and the same
        # message. Keeping it would mean keeping a branch no test can distinguish from its absence,
        # which is a branch that will quietly stop working.
        destination = (resolved_target / member.name).resolve()
        if destination != resolved_target and resolved_target not in destination.parents:
            raise ExtractionRefused(
                f"member {member.name!r} resolves outside the target directory — refusing the "
                f"whole archive."
            )
        yield member


def extract_archive(archive: Path, target: Path) -> int:
    """Extract one archive into ``target``; return the number of members written.

    The bytes are copied out by hand rather than through ``TarFile.extract``, and that is a safety
    property rather than a style one. ``extract`` applies the member's stored metadata — mode, and
    on some versions owner and times — and its behaviour around unsafe members changes across
    Python versions (3.12 added the ``filter`` argument, 3.14 changes its default). Writing the file
    content and nothing else makes this script's behaviour identical on every version it claims to
    support, and makes "it only ever writes plain files with the running user's own umask"
    structural instead of a thing the standard library happens to be doing this year."""
    _decompressor, stream = zstd_reader(archive)
    written = 0
    try:
        with tarfile.open(fileobj=io.BufferedReader(stream), mode="r|") as tar:
            for member in safe_members(tar, target):
                destination = target / member.name
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                if source is None:  # pragma: no cover — safe_members already refused these
                    raise ExtractionRefused(f"member {member.name!r} carries no content stream")
                with open(destination, "wb") as handle:
                    shutil.copyfileobj(source, handle)
                written += 1
    finally:
        stream.close()
    return written


def run(share: Path, target: Path, *, force: bool) -> int:
    """Extract every new or changed archive under ``share`` into ``target``. Returns an exit code."""
    archives = find_archives(share)
    if not archives:
        print(f"no {ARCHIVE_SUFFIX} archives under {share} — nothing to extract.", file=sys.stderr)
        return 2
    name, probe = zstd_reader(archives[0])
    probe.close()
    print(f"decompressing with {name}")

    state_path = share / STATE_FILE
    state = {} if force else load_state(state_path)
    target.mkdir(parents=True, exist_ok=True)

    extracted = skipped = members = 0
    for archive in archives:
        key = archive.relative_to(share).as_posix()
        digest = sha256_of(archive)
        if state.get(key) == digest:
            skipped += 1
            continue
        try:
            members += extract_archive(archive, target)
        except ExtractionRefused as exc:
            print(f"REFUSED {key}: {exc}", file=sys.stderr)
            save_state(state_path, state)
            return 1
        state[key] = digest
        extracted += 1
        print(f"  extracted {key}")
    save_state(state_path, state)

    print(
        f"\n{extracted} archive(s) extracted ({members} files), {skipped} unchanged and skipped, "
        f"{len(archives)} in the share."
    )
    print(f"target: {target.resolve()}")
    if extracted:
        print(
            "\nNext:\n"
            f"    export CMT_OUTPUT={target.resolve()}\n"
            "    python -m cmt.analysis\n"
            "(see README.md for the pinned commit to install first)"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python extract.py",
        description=(
            "Extract a ComplexMultiTrigger data share into one directory that becomes a valid "
            "CMT_OUTPUT. Re-run after a refresh: only new or changed archives are extracted."
        ),
    )
    parser.add_argument(
        "--into", type=Path, default=Path(DEFAULT_TARGET),
        help=f"the directory to extract into (default: {DEFAULT_TARGET})",
    )
    parser.add_argument(
        "--share", type=Path, default=None,
        help="the directory holding the archives (default: this script's own directory)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help=f"re-extract every archive, ignoring {STATE_FILE}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    share = args.share if args.share is not None else Path(__file__).resolve().parent
    return run(share, args.into, force=bool(args.force))


if __name__ == "__main__":
    raise SystemExit(main())
