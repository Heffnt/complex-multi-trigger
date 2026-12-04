"""The ``checkpoint`` level — the ONE thing a downstream node attaches to (TRANSITION.md §4.1).

**Why a level rather than three special cases.** Inference, probes, mitigations and interp all need
the same thing: a set of weights to run. Before this level existed the tree had three separate ways
to say that, and two of them lied:

* a **trained** checkpoint — ``epoch-N/`` under a ``training+`` node — was the honest one;
* the **epoch-0 pseudo-node** — a ``training+`` node carrying ``backend: "none"`` and, in every
  sweep that produced one, a tuning method and a learning rate that were never used, under which an
  ``epoch-0/`` marker dir stood in for a checkpoint that no training run ever wrote. It claimed
  training conditions for a model this tree did not train;
* the **``model+`` scope** — a second, parallel addressing scheme, a top-level sibling of the
  ``function+`` trees, keyed on ``{base_model}`` alone, holding artifacts fitted to a base model
  (the base perplexity, the SAE dictionary). It was the imported checkpoint under another name,
  reachable by no chain walk and projected into no column.

All three are one concept with two producers, so this module is one concept with two producers:

* ``trained`` — epoch N of a training run. Structurally addressed: the ``epoch-N/`` dir names its
  epoch and its parent ``training+`` node carries the conditions. Never materialized as a
  content-addressed node, so no trained checkpoint re-keys by this level existing.
* ``imported`` — a checkpoint this tree did not produce, pinned by content (``base_model`` =
  ``id@commit``). A real content-addressed ``checkpoint+<slug>+<hash>`` node.

**Why ``origin`` is a hashed field and not a derived tag.** An imported checkpoint's identity is
"these exact weights, from outside" — the discriminator is the level's own content, exactly as
``derivation`` was the dataset level's when that level had two producers. Deriving it from the
directory name instead would make it a read-key nobody owns, which is the mis-join class D2 exists
to prevent. It is also PROJECTED (``checkpoint.origin``), so imported-vs-native is a query rather
than an archaeology exercise over path shapes.

**Why one address serves two placements.** An imported checkpoint's config mentions no function and
no dataset, so its node NAME is the same wherever it is ensured. That is what lets the same
checkpoint be both the parent of a dataset-scoped base evaluation
(``function+/dataset+/checkpoint+…/inference+/…`` — the eval needs the dataset's test split) and the
top-level home of the model-scoped fitted artifacts (``checkpoint+…/dictionary+…/``) that the
``model+`` scope used to hold. Two placements, one identity, no second addressing scheme.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt import config
from cmt.artifact_tree import tree
from cmt.config_levels import CheckpointCfg, IMPORTED, TRAINED

# The level token — the ``checkpoint`` in ``checkpoint+<slug>+<hash>``. Spelled once here; the
# read-side predicate below is the only thing that ever compares a directory name against it.
LEVEL = "checkpoint"
_PREFIX = f"{LEVEL}+"

# The structural name of a TRAINED checkpoint: ``epoch-<N>``. The trained producer is addressed by
# its position (training node + epoch index), not by a content hash, so this prefix is its whole
# identity surface at the layout level.
EPOCH_PREFIX = "epoch-"


def imported_config(base_model: str) -> CheckpointCfg:
    """The hashed config of an imported checkpoint: its origin plus the pin it was imported from.

    ``base_model`` is the same ``id@commit`` string the training level hashes, so an imported
    checkpoint and a training run that fine-tunes from it agree on what "that model" means."""
    return {"origin": IMPORTED, "base_model": base_model}


def trained_config() -> CheckpointCfg:
    """The (never-materialized) config of a TRAINED checkpoint: its origin, and nothing else.

    A trained checkpoint is addressed by position — the ``epoch-N`` dir under a ``training+`` node —
    so this config is never written to disk and never hashed; it exists so the PROJECTION is uniform
    across producers. ``checkpoint.origin`` carrying ``"trained"`` on every native row is what makes
    ``origin`` a queryable field rather than a column only baseline rows have."""
    return {"origin": TRAINED}


def imported_slug(base_model: str) -> str:
    """The human-readable params slug of an imported checkpoint node (identity rests on the hash).

    The unpinned short model id, routed through the ``id@commit`` splitter home
    (:func:`cmt.config.short_model_name`) rather than a re-spelled ``@``-split."""
    return tree.build_slug([config.short_model_name(base_model)])


def imported_dir(parent: Path, base_model: str) -> Path:
    """The (unmaterialized) directory of the imported checkpoint for ``base_model`` under ``parent``.

    ``parent`` is a ``dataset+`` dir for a base evaluation, or the artifacts root for the
    model-scoped fitted artifacts — the config mentions neither, so the node NAME is identical in
    both placements and the two are the same checkpoint."""
    cfg = imported_config(base_model)
    return parent / tree.node_name(LEVEL, imported_slug(base_model), cfg)


def is_imported_dir(node: Path) -> bool:
    """Whether ``node`` is an imported-checkpoint node dir — the ONE read-side name test."""
    return node.name.startswith(_PREFIX)


def is_trained_dir(node: Path) -> bool:
    """Whether ``node`` is a trained-checkpoint (``epoch-N``) dir — name shape only.

    True for an in-flight ``epoch-N.tmp`` too; :func:`resolve` is what rejects those, by failing to
    parse the epoch index. Kept separate so a caller enumerating candidate dirs and a caller
    resolving one do not disagree about what a checkpoint dir looks like."""
    return node.name.startswith(EPOCH_PREFIX)


def is_checkpoint_dir(node: Path) -> bool:
    """Whether ``node`` names a checkpoint of EITHER producer."""
    return is_imported_dir(node) or is_trained_dir(node)


def trained_epoch(node: Path) -> int | None:
    """The integer N of an ``epoch-<N>`` dir, or ``None`` when the name is not exactly that.

    ``None`` (never an exception) for the in-flight ``epoch-<N>.tmp`` dirs a concurrent training run
    leaves in an append-only tree: every enumerator must skip them rather than crash."""
    name = node.name
    if not name.startswith(EPOCH_PREFIX):
        return None
    suffix = name[len(EPOCH_PREFIX):]
    return int(suffix) if suffix.isdigit() else None


@dataclass(frozen=True)
class CheckpointRef:
    """A resolved checkpoint: which producer made it, and the chain it hangs in.

    ``config`` is the checkpoint level's config — read off disk for an imported node, DERIVED for a
    trained one (``{"origin": "trained"}``), which is what makes ``checkpoint.origin`` a column on
    every row rather than a column only baseline rows carry.

    ``training_dir`` is ``None`` for an imported checkpoint, and that absence is the point: there is
    no training run, so there are no training conditions to report. The pseudo-node reported them
    anyway. ``epoch`` is 0 for an imported checkpoint — epochs of training applied to it, which is
    the same number the read side has always carried for a base evaluation."""

    path: Path
    origin: str
    epoch: int
    training_dir: Path | None
    dataset_dir: Path
    config: dict[str, Any]

    @property
    def training_config(self) -> dict[str, Any]:
        """The training conditions, or ``{}`` when there was no training run.

        Empty — never a synthesized stand-in. A projection that null-fills the ``training.*``
        columns says "this model was not trained here"; the pseudo-node's fabricated backend /
        tuning / lr said something false."""
        if self.training_dir is None:
            return {}
        return tree.read_config(self.training_dir)


def resolve(node: Path) -> CheckpointRef | None:
    """Resolve a checkpoint dir of either producer, or ``None`` if ``node`` is not one.

    The ONE read-inverse of this level's two layouts. Returns ``None`` (never raises) on a dir that
    only looks like a checkpoint — an in-flight ``epoch-N.tmp`` — so every enumerating read path
    skips it with one check instead of each re-spelling the tolerance.

    A :class:`CheckpointRef` promises a ``dataset_dir``, so this resolves a checkpoint IN A CHAIN.
    Called on the TOP-LEVEL placement (the model-scoped fitted-artifact home, which has no dataset
    ancestor) it fails loud through ``nearest_dataset_dir`` — correctly: that placement is reached by
    :func:`imported_dir` from a base model, never by inverting a path, and returning a ref with a
    fabricated dataset would be the pseudo-node's mistake in miniature."""
    from cmt.artifact_tree import nav

    if is_imported_dir(node):
        cfg = tree.read_config(node)
        return CheckpointRef(
            path=node,
            origin=str(cfg.get("origin", IMPORTED)),
            epoch=0,
            training_dir=None,
            dataset_dir=nav.nearest_dataset_dir(node),
            config=cfg,
        )
    epoch = trained_epoch(node)
    if epoch is None:
        return None
    training_dir = node.parent
    return CheckpointRef(
        path=node,
        origin=TRAINED,
        epoch=epoch,
        training_dir=training_dir,
        dataset_dir=nav.nearest_dataset_dir(training_dir),
        config=dict(trained_config()),
    )
