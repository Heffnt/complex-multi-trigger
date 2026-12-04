"""The channel-compiler guard (D25 `compiled-channels`; C6 `generated-or-guarded`).

``tests/guards/test_bb_agents_md.py`` holds the BOOT SURFACE's properties (its budget, its
citations, its own blocks). This file holds the compiler's, across every channel file it targets:

1. **Every compiled block round-trips byte-stable** — a source-registry edit without
   ``python -m tests.guards.regen`` is red, in the constitution and in a skill body exactly as in
   AGENTS.md. This is the contract-rung half of D25.
2. **The compiler is multi-file and non-vacuous** — the block set is non-empty, spans more than one
   target file, and every target file exists. §3.1(b)'s general lesson: *a conformance check that
   can pass over nothing is not a check.* Emptying ``COMPILED_CHANNELS`` would leave the
   byte-stability check passing over zero blocks while the law reported itself satisfied, so the
   non-vacuity assertion is part of the law, not a nicety.
3. **Every block pays rent and is uniquely addressable** — a non-empty ``admission`` (D13: a block
   states why it earns its place in whatever surface carries it) and a unique ``name``, because the
   replace pattern is anchored on the name ALONE across all files: two blocks sharing a name would
   have each write clobber the other's target.
4. **The fence has teeth** — ``assert_not_restated_in_channels`` actually catches a hand-restatement
   and actually exempts a compiled one. Without this the D25 fence could silently grade nothing (an
   empty channel corpus, a marker regex that swallows the file) and every `channel_no_restate` row
   in ``HOMES`` would pass vacuously.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.guards.home_guards import (
    REPO_ROOT,
    _channel_files,
    assert_not_restated_in_channels,
    channel_text,
)
from tests.guards.regen import (
    COMPILED_CHANNELS,
    REGEN_COMMAND,
    MarkerBlock,
    block_path,
    current_marker_block,
    render_marker_block,
)


@pytest.mark.parametrize("block", COMPILED_CHANNELS, ids=[b.name for b in COMPILED_CHANNELS])
def test_compiled_block_is_byte_stable(block: MarkerBlock) -> None:
    assert current_marker_block(block) == render_marker_block(block), (
        f"the {block.name} block in {block.path} is stale (its source registry changed, or it was "
        f"hand-edited) — regenerate: {REGEN_COMMAND}"
    )


def test_compiler_is_multi_file_and_non_vacuous() -> None:
    """An empty (or single-file) block set would make every other check here pass over nothing."""
    assert COMPILED_CHANNELS, (
        "COMPILED_CHANNELS is empty — the channel compiler would report itself satisfied while "
        "compiling nothing (the vacuous-conformance failure mode, TRANSITION.md §3.1b)"
    )
    paths = {block.path for block in COMPILED_CHANNELS}
    assert len(paths) > 1, (
        f"the compiler targets only {paths} — D25 makes it the mechanism for EVERY channel (boot "
        f"surface, law, skill bodies, hooks), not an AGENTS.md device; a single-target compiler is "
        f"the old B11 mechanism wearing the doctrine's name"
    )
    missing = sorted(p for p in paths if not (REPO_ROOT / p).is_file())
    assert not missing, f"compiled-channel target file(s) do not exist: {missing}"


def test_block_names_are_unique_and_admissions_non_empty() -> None:
    names = [block.name for block in COMPILED_CHANNELS]
    dupes = sorted({n for n in names if names.count(n) > 1})
    assert not dupes, (
        f"duplicate marker-block name(s) {dupes} — the replace pattern is anchored on the name "
        f"alone across ALL target files, so duplicates clobber each other"
    )
    unpaid = [b.name for b in COMPILED_CHANNELS if not b.admission.strip()]
    assert not unpaid, (
        f"compiled block(s) with no admission justification {unpaid} — D13: a block states why it "
        f"earns its rent in the surface that carries it"
    )


def test_every_block_resolves_to_its_own_file() -> None:
    """``block_path`` is the ONE resolution of a block's target: the rendered block must be findable
    in the file the block names, and nowhere else claims it."""
    for block in COMPILED_CHANNELS:
        text = block_path(block).read_text(encoding="utf-8")
        assert f"{block.name}:BEGIN" in text and f"{block.name}:END" in text, (
            f"{block.path} does not carry the {block.name} markers"
        )


# ---------------------------------------------------------------------------
# (4) The fence's teeth. The live `HOMES` rows using `channel_no_restate` run in
# test_bb_canonical_homes; here we prove the PRIMITIVE distinguishes a hand-restatement from a
# compiled one, which is what makes those rows mean anything.
# ---------------------------------------------------------------------------


def test_channel_corpus_is_non_empty() -> None:
    """A fence over an empty corpus is a fence over nothing."""
    files = _channel_files()
    assert len(files) > 10, f"the channel corpus resolved to only {len(files)} file(s)"
    rels = {p.relative_to(REPO_ROOT).as_posix() for p in files}
    for expected in ("AGENTS.md", "vqc/constitution.md", "dev/skills/canonical-home-audit/SKILL.md"):
        assert expected in rels, f"{expected} is not in the channel corpus — the fence would miss it"


def test_channel_text_blanks_compiled_blocks_only() -> None:
    """Compiled content is exempt BY CONSTRUCTION; hand-written content around it is not."""
    agents = channel_text(REPO_ROOT / "AGENTS.md")
    assert "## Standing orders" in agents, "channel_text swallowed hand-written prose"
    assert "vqc-agents-skills:BEGIN" not in agents, "channel_text left a compiled block visible"
    # The skill description lives ONLY inside the compiled index on the boot surface.
    assert "Periodic backstop that sweeps" not in agents


def test_restatement_fence_catches_a_planted_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The witness: a hand-written channel file carrying registry content is RED, and the same
    content inside a compiled block is GREEN."""
    monkeypatch.setattr("tests.guards.home_guards.REPO_ROOT", tmp_path)
    fragment = "alpha -> beta -> gamma"
    (tmp_path / "home.md").write_text(f"the statute: {fragment}\n", encoding="utf-8")

    # Clean: the fragment appears only in the declared home file.
    assert_not_restated_in_channels((fragment,), ("home.md",))

    # Planted restatement in a second channel file -> red.
    (tmp_path / "copy.md").write_text(f"as everyone knows, {fragment}.\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="hand-restates registry content"):
        assert_not_restated_in_channels((fragment,), ("home.md",))

    # Compiling it (wrapping in a marker block) is what makes it legal again.
    (tmp_path / "copy.md").write_text(
        f"<!-- x-block:BEGIN — generated -->\n{fragment}\n<!-- x-block:END -->\n", encoding="utf-8"
    )
    assert_not_restated_in_channels((fragment,), ("home.md",))

    # An exemption also clears it — and carries its rationale.
    (tmp_path / "copy.md").write_text(f"prose: {fragment}\n", encoding="utf-8")
    assert_not_restated_in_channels(
        (fragment,), ("home.md",), (("copy.md", "the article's own operative text"),)
    )


def test_restatement_fence_ignores_non_channel_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Registries and code are the SOURCES channels compile from — never graded as channels."""
    monkeypatch.setattr("tests.guards.home_guards.REPO_ROOT", tmp_path)
    fragment = "alpha -> beta -> gamma"
    (tmp_path / "statute.py").write_text(f'LADDER = "{fragment}"\n', encoding="utf-8")
    (tmp_path / "registry.yaml").write_text(f"orders: {fragment}\n", encoding="utf-8")
    assert_not_restated_in_channels((fragment,), ())
