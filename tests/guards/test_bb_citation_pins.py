"""The two PINNED-NOT-VENDORED resolvers: the WikiTom paper vault and the reference-code cache.

Neither body of external material lives in this repository, and neither may. Paper full text is
copyrighted (arXiv's licence grants no third-party redistribution; published versions belong to
ACL/IEEE/ACM/Springer), and vendoring ~130 upstream repos into an MIT distribution both mixes
incompatible licences and undermines ``THIRD_PARTY.md``'s independent-reimplementation claim. So the
registry stores a SLUG plus a content hash, the root comes from configuration exactly as
``CMT_OUTPUT`` does, and these tests fence the resolver's behavior on a machine that has neither.

The load-bearing property is that **all three outcomes are distinguishable**. Conflating "the vault
is not configured here" with "this paper was never ingested" would silently convert a WikiTom-side
gap into an unfalsifiable shrug.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from cmt import citations
from cmt.citations import CacheState, VaultState


def test_the_repo_hardcodes_no_vault_path() -> None:
    """The vault root is READ FROM THE ENVIRONMENT and never spelled in-tree — a hardcoded laptop
    path would make the registry unusable everywhere else and leak a private tree layout."""
    src = Path(citations.__file__).read_text(encoding="utf-8")
    assert citations.VAULT_ENV_VAR in src
    for leak in ("C:/Users", "C:\\Users", "/home/", "WikiTom/boolean-backdoor"):
        assert leak not in src, leak


def test_unconfigured_root_is_its_own_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """STATE 1 — root unconfigured. An agent on a machine without the vault gets a clean
    "not available here", NOT a claim about the paper."""
    monkeypatch.delenv(citations.VAULT_ENV_VAR, raising=False)
    r = citations.resolve_vault("aspirer")
    assert r.state is VaultState.ROOT_UNCONFIGURED
    assert r.verified is False and r.path is None
    assert citations.VAULT_ENV_VAR in r.detail
    assert citations.fulltext_path("aspirer") is None


def test_absent_slug_is_a_wikitom_side_gap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """STATE 2 — slug absent. The vault IS configured and the paper is simply not ingested; that is
    a recordable gap on the WikiTom side, not a defect in this repo (9 of the 15 slugs the deleted
    manifests pinned were in exactly this position — the todo claimed 2)."""
    monkeypatch.setenv(citations.VAULT_ENV_VAR, str(tmp_path))
    r = citations.resolve_vault("aspirer")
    assert r.state is VaultState.SLUG_ABSENT
    assert r.verified is False
    assert "not ingested" in r.detail


def _plant(root: Path, slug: str, body: bytes) -> Path:
    d = root / citations.VAULT_PAPERS / slug
    d.mkdir(parents=True, exist_ok=True)
    p = d / citations.VAULT_ARTIFACT
    p.write_bytes(body)
    return p


def test_present_and_verified_requires_the_hash_to_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """STATE 3 — present. ``verified`` is True ONLY when the artifact's sha256 equals the row's pin.

    The content hash is what makes the pin a pin: without it "present" would mean "some file with
    the right name exists", which detects no drift at all."""
    w = citations.work("aspirer")
    assert w.wikitom_sha256, "the aspirer row must keep its content hash"
    monkeypatch.setenv(citations.VAULT_ENV_VAR, str(tmp_path))

    body = b"a summary whose bytes are not the pinned ones\n"
    _plant(tmp_path, w.wikitom_slug, body)
    drifted = citations.resolve_vault("aspirer")
    assert drifted.state is VaultState.PRESENT
    assert drifted.verified is False
    assert "content drift" in drifted.detail
    assert hashlib.sha256(body).hexdigest() in drifted.detail


def test_a_matching_hash_verifies(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The positive leg: bytes hashing to the pin resolve as present AND verified."""
    w = citations.work("aspirer")
    # Search for bytes with the pinned digest is impossible, so pin a scratch row instead: verify
    # the resolver against a synthetic work whose hash we compute from the planted bytes.
    body = b"synthetic pinned artifact\n"
    digest = hashlib.sha256(body).hexdigest()
    synthetic = citations.Work(
        slug="_scratch", title="scratch", wikitom_slug="_scratch", wikitom_sha256=digest
    )
    monkeypatch.setenv(citations.VAULT_ENV_VAR, str(tmp_path))
    monkeypatch.setitem(citations._BY_SLUG, "_scratch", synthetic)
    _plant(tmp_path, "_scratch", body)
    r = citations.resolve_vault("_scratch")
    assert r.state is VaultState.PRESENT and r.verified is True and r.detail == "verified"
    assert w.wikitom_slug != "_scratch"  # the real row is untouched


def test_reference_cache_states(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The reference-code cache mirrors the vault's shape: no pin / not cloned here / present, with
    ``verified`` gated on the clone's HEAD equalling the in-tree commit pin."""
    monkeypatch.setenv(citations.CACHE_ENV_VAR, str(tmp_path))
    pinned = next(w for w in citations.works() if w.repo_url and w.repo_commit)
    unpinned = next(w for w in citations.works() if not w.repo_url)

    assert citations.resolve_reference_repo(unpinned.slug).state is CacheState.NO_PIN

    absent = citations.resolve_reference_repo(pinned.slug)
    assert absent.state is CacheState.REPO_ABSENT
    assert pinned.repo_commit in absent.detail

    (tmp_path / pinned.slug).mkdir(parents=True)
    drift = citations.resolve_reference_repo(pinned.slug, head="0" * 40)
    assert drift.state is CacheState.PRESENT and drift.verified is False
    assert "pin drift" in drift.detail

    ok = citations.resolve_reference_repo(pinned.slug, head=pinned.repo_commit)
    assert ok.state is CacheState.PRESENT and ok.verified is True


def test_the_clone_cache_is_never_committed() -> None:
    """The cache is gitignored, like ``data/raw/`` — the PINS are in-tree, the bytes are not."""
    ignore = (Path(citations.__file__).resolve().parents[1] / ".gitignore").read_text(
        encoding="utf-8"
    )
    assert "reference_repos" in ignore


def test_pin_coverage_is_recorded_as_data() -> None:
    """How many rows carry a commit pin is a FINDING about the registry, recorded not asserted
    (D15 `numbers-as-data`). The only mechanical claim is the schema one: a pin implies a repo."""
    total = len(citations.works())
    with_repo = sum(1 for w in citations.works() if w.repo_url)
    pinned = sum(1 for w in citations.works() if w.repo_commit)
    print(f"citation registry: {total} works, {with_repo} with an upstream repo, {pinned} pinned")
    assert pinned <= with_repo
