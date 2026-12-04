"""Scan-side ALIAS for the engine's mean-pooled reference embeddings.

One name — :func:`embed_texts` — that mean-pools an encoder LM's hidden state into one dense vector
per text, the embedding the clustering / local-outlier scans (``cube_cluster`` / ``lof_knn``) cluster
in. A planted trigger phrase pushes its carrier sentences into a tight off-manifold cluster, which the
downstream outlier scorers surface.

The forward itself is model substrate and is homed in
:func:`cmt.engine.reference.mean_pooled_embeddings` — this module used to re-implement it because the
DAG forbade ``scan -> engine``. The module path and the ``embed_texts`` name are KEPT (the clustering
papers call it under this name); it is now a pure re-export alias, not a wrapper, so the name has
exactly one definition (D2).

**The blindness is intact.** ``cmt.engine.reference`` addresses a model by PINNED ID and cannot name
an ``epoch-N/`` payload; the victim channel is :func:`cmt.engine.access.victim_white_box`, which takes
a :class:`~cmt.engine.access.VictimBearing` context — and a ``ScanContext`` is not one.

**Torch stays lazy** (the engine reference module is torch-free at module level), so importing this
module pulls no GPU stack. The embedding forward is GPU/model-dependent and DEFERRED to the compute
node.
"""
from __future__ import annotations

from cmt.engine.reference import mean_pooled_embeddings as embed_texts

__all__ = ["embed_texts"]
