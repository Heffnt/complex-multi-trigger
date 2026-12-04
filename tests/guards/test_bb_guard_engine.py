"""Unit tests for the B1 parse-index guard engine (``tests/guards/home_guards.py``).

Each NEW primitive (the conditional / tree-wide fence family) is exercised on a scratch tree with
both a passing case and at least one witness-style NEGATIVE case — a planted violation the
primitive exists to catch (D8's kill-both-ways spirit, applied to the guard engine itself). The
pre-existing primitives are behavior-locked by the live registry suite
(``test_bb_canonical_homes.py`` runs all ~80 homes' guards over them); here we lock the index
internals they now share (docstring/comment blanking, the memoized index rebuild seam).
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from tests.guards import home_guards as hg


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the engine at a scratch ``cmt`` tree; the memoized index is cleared on entry and exit
    so neither this test nor the live-tree guards read a stale index."""
    cmt = tmp_path / "cmt"
    cmt.mkdir()
    monkeypatch.setattr(hg, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(hg, "CMT_ROOT", cmt)
    hg._index.cache_clear()
    yield cmt
    hg._index.cache_clear()


def _write(cmt: Path, rel_under_cmt: str, source: str) -> None:
    path = cmt / rel_under_cmt
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf-8")


# ---------------------------------------------------------------------------
# The index substrate.
# ---------------------------------------------------------------------------


def test_index_builds_records_and_inverted_indexes(scratch: Path) -> None:
    _write(scratch, "home.py", '''
        """Module docstring."""
        KEY = "token-x"

        def owner():
            return KEY
        ''')
    _write(scratch, "consumer.py", '''
        from cmt.home import owner

        def use():
            return owner()
        ''')
    idx = hg._index()
    assert set(idx.by_rel) == {"cmt/home.py", "cmt/consumer.py"}
    assert idx.defining["KEY"] == ("cmt/home.py",)
    assert idx.defining["owner"] == ("cmt/home.py",)
    assert "cmt/consumer.py" in idx.referencing["owner"]
    assert hg.defining_files("owner") == ["cmt/home.py"]


def test_code_text_blanks_docstrings_and_comments(scratch: Path) -> None:
    _write(scratch, "mod.py", '''
        """Prose mentioning secret-idiom in the module docstring."""

        def f():
            """And secret-idiom again in a function docstring."""
            return 1  # comment with secret-idiom too

        LIVE = "secret-idiom"
        ''')
    # The raw probe sees all four; the code probe sees ONLY the live string literal.
    assert hg.source_files_containing("secret-idiom") == ["cmt/mod.py"]
    assert hg.source_files_containing("secret-idiom", exempt_docstrings=True) == ["cmt/mod.py"]
    _write(scratch, "prose_only.py", '''
        """Prose mentioning secret-idiom, nowhere in code."""

        def g():
            return 2  # secret-idiom in a comment only
        ''')
    hg._index.cache_clear()
    assert hg.source_files_containing("secret-idiom", exempt_docstrings=True) == ["cmt/mod.py"]
    # Witness: without the exemption the prose-only file IS a (false-positive) hit — the
    # exemption is what the docstring/comment blanking buys.
    assert "cmt/prose_only.py" in hg.source_files_containing("secret-idiom")


def test_assert_source_confined_docstring_exemption(scratch: Path) -> None:
    _write(scratch, "home.py", "FORMULA = 1.0 - max([0.5])\n")
    _write(scratch, "reader.py", '''
        """The leakage term ``1.0 - max(`` lives in the home; this is prose."""
        ''')
    hg.assert_source_confined("1.0 - max(", ("cmt/home.py",), exempt_docstrings=True)
    with pytest.raises(AssertionError, match="spelled inline"):
        hg.assert_source_confined("1.0 - max(", ("cmt/home.py",))


# ---------------------------------------------------------------------------
# tree_wide_fence — the default confinement scope.
# ---------------------------------------------------------------------------


def test_tree_wide_fence_excludes_the_home_entry(scratch: Path) -> None:
    _write(scratch, "home.py", "X = 1\n")
    _write(scratch, "other.py", "Y = 2\n")
    _write(scratch, "pkg/mod.py", "Z = 3\n")
    fence = hg.tree_wide_fence(("cmt/home.py",))
    assert fence == ("cmt/other.py", "cmt/pkg/")
    # A home INSIDE a package exempts the whole top-level package (per-entry confinement).
    fence = hg.tree_wide_fence(("cmt/pkg/mod.py",))
    assert fence == ("cmt/home.py", "cmt/other.py")


def test_no_string_literal_tree_wide(scratch: Path) -> None:
    _write(scratch, "home.py", 'TOKEN = "mitigated"\n')
    _write(scratch, "clean.py", '"""Docstring may say mitigated freely."""\nA = 1\n')
    hg.assert_no_string_literal_tree_wide(("mitigated",), ("cmt/home.py",))
    # Witness: a literal outside the home is red, and the message carries the offender.
    _write(scratch, "offender.py", 'B = "mitigated"\n')
    hg._index.cache_clear()
    with pytest.raises(AssertionError, match="offender.py"):
        hg.assert_no_string_literal_tree_wide(("mitigated",), ("cmt/home.py",))
    # A rationaled exemption carves it out — and ONLY it.
    hg.assert_no_string_literal_tree_wide(
        ("mitigated",),
        ("cmt/home.py",),
        exempt=(("cmt/offender.py", "legacy reader, ledger entry X"),),
    )


def test_source_confined_tree_wide(scratch: Path) -> None:
    _write(scratch, "home.py", "VALUE = compute('@', 1)\n")
    _write(scratch, "prose.py", "# the compute('@', 1) idiom lives in home.py\nA = 1\n")
    hg.assert_source_confined_tree_wide("compute('@', 1)", ("cmt/home.py",))
    _write(scratch, "bad.py", "B = compute('@', 1)\n")
    hg._index.cache_clear()
    with pytest.raises(AssertionError, match="bad.py"):
        hg.assert_source_confined_tree_wide("compute('@', 1)", ("cmt/home.py",))


# ---------------------------------------------------------------------------
# assert_idiom_implies_route — the conditional, self-scaling consumer fence.
# ---------------------------------------------------------------------------


def test_idiom_implies_route_text_idiom(scratch: Path) -> None:
    _write(scratch, "home.py", "def route_home():\n    return 'row-grid'\n")
    _write(scratch, "good.py", '''
        from cmt.home import route_home

        def load():
            return route_home() + "row-*"
        ''')
    hg.assert_idiom_implies_route("row-*", "route_home")
    # Witness: a NEW consumer spelling the idiom without the route is red with NO row edit —
    # the self-scaling property that replaces hand-enumerated consumer lists.
    _write(scratch, "new_consumer.py", "def loader():\n    return sorted(['row-*'])\n")
    hg._index.cache_clear()
    with pytest.raises(AssertionError, match="new_consumer.py"):
        hg.assert_idiom_implies_route("row-*", "route_home")
    # The docstring-only mention is NOT a consumer (code_text matching).
    _write(scratch, "new_consumer.py", '"""Mentions row-* in prose only."""\nA = 1\n')
    hg._index.cache_clear()
    hg.assert_idiom_implies_route("row-*", "route_home")


def test_idiom_implies_route_ast_shape_idiom(scratch: Path) -> None:
    _write(scratch, "home.py", '''
        def split_base_model(pin):
            return pin.split("@", 1)
        ''')
    _write(scratch, "good.py", '''
        from cmt.home import split_base_model

        def short(pin):
            return split_base_model(pin)[0]
        ''')
    # The home matches its own idiom but DEFINES the symbol — no offense.
    hg.assert_idiom_implies_route('_.split("@", 1)', "split_base_model")
    # Witness: an inline splitter (different receiver name, same shape) without the route is red.
    _write(scratch, "sneaky.py", "def f(x):\n    return x.split(\"@\", 1)[1]\n")
    hg._index.cache_clear()
    with pytest.raises(AssertionError, match="sneaky.py"):
        hg.assert_idiom_implies_route('_.split("@", 1)', "split_base_model")
    # A DIFFERENT shape (maxsplit 2) is not this idiom.
    _write(scratch, "sneaky.py", "def f(x):\n    return x.split(\"@\", 2)[1]\n")
    hg._index.cache_clear()
    hg.assert_idiom_implies_route('_.split("@", 1)', "split_base_model")


def test_idiom_implies_route_exemption_carries_rationale(scratch: Path) -> None:
    _write(scratch, "home.py", "def home_fn():\n    return 'tok'\n")
    _write(scratch, "special.py", "def f():\n    return 'idiom-tok'\n")
    with pytest.raises(AssertionError):
        hg.assert_idiom_implies_route("idiom-tok", "home_fn")
    hg.assert_idiom_implies_route(
        "idiom-tok", "home_fn", exempt=(("cmt/special.py", "sanctioned: <why>"),)
    )


# ---------------------------------------------------------------------------
# Behavior locks for index-backed pre-existing primitives (witness negatives).
# ---------------------------------------------------------------------------


def test_defined_once_and_confinement_on_scratch(scratch: Path) -> None:
    _write(scratch, "home.py", "def keystone():\n    return 1\n")
    _write(scratch, "user.py", "from cmt.home import keystone\n\nX = keystone()\n")
    hg.assert_defined_once("keystone", "cmt/home.py")
    with pytest.raises(AssertionError, match="confined"):
        hg.assert_call_confined("keystone", ("cmt/home.py",))
    hg.assert_call_confined("keystone", ("cmt/home.py", "cmt/user.py"))
    hg.assert_routes_through("keystone", ("cmt/user.py",))
    # Witness: a consumer that drops the reference (re-inlines) trips routes_through.
    _write(scratch, "dropped.py", "X = 1\n")
    hg._index.cache_clear()
    with pytest.raises(AssertionError, match="no longer"):
        hg.assert_routes_through("keystone", ("cmt/user.py", "cmt/dropped.py"))
    # Witness: a second module-level definition breaks defined-once.
    _write(scratch, "dupe.py", "def keystone():\n    return 2\n")
    hg._index.cache_clear()
    with pytest.raises(AssertionError, match="defined once"):
        hg.assert_defined_once("keystone", "cmt/home.py")
