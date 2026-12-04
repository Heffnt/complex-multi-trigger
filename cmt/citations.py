"""The citation registry — ONE row per WORK, referenced by slug from wherever it is used.

This is the single home of *who to credit* (VQC C1 `one-home`; TRANSITION §4.7). It replaces five
hand-synced surfaces: 76 per-package ``paper.toml`` manifests, 53 in-code ``Attribution(...)``
constructions, the 14 trigger methods that carried BOTH, the tab-separated
``reference_repos/paper_links.md`` index, and the prose attributions in probe docstrings.

**Why a registry of works and not a class attribute holding content.** The mapping is one-to-many in
BOTH directions: one paper backs several methods (ROME backs three interp methods; MetaBackdoor backs
two poisoning packages), and plenty of things needing credit are not methods at all (the vendored
baukit port in ``cmt/engine/nethook.py``, the third-party guard models downloaded at runtime). So a
:class:`Work` is a row keyed by a stable ``slug``, and a consumer declares a :class:`Citation`
*reference* to that slug — never a copy of the content.

**How a consumer declares its citation.** A module-level or class-level ``paper`` attribute::

    paper = Citation("beear")                                   # a recipe module or recipe class
    paper = Citation("hidden-killer-synbkd",                     # the SOURCE of the mechanism
                     mechanism="syntactic-rewrite",              # the shared-mechanism name
                     also=("synghost",))                         # namesake / companion / model rows

A class-level ``paper`` wins over its module's; a module-level ``paper`` covers every recipe class in
that module. The references are discovered by AST scan (:func:`declared_citations`) — no import, so
the reader stays torch-free and needs no new layer edge to reach the probe kind.

**The three checks** (``tests/guards/test_bb_citations.py``, statute :mod:`cmt.citations` itself):

1. **resolve** — every declared reference names a live row (:func:`unresolved_references`).
2. **referenced** — every row is referenced by something; an unreferenced row is dead weight
   (C4 `live-tree`; :func:`unreferenced_works`).
3. **source-of-mechanism** — the cited work is the SOURCE of the implemented mechanism
   (:func:`mechanism_violations`). Neither of the first two can see this class of error: the live
   case is ``synghost``, whose ported mechanism its own manifest recorded as "PRIOR WORK (Qi et al.'s
   Hidden Killer) … NOT SynGhost's own novelty" — a structural near-duplicate of
   ``hidden_killer_synbkd`` that passed both other checks. A row that is not the source of what CMT
   implements from it declares :attr:`Work.prior_art`, and citing such a row as a SOURCE is red.

Plus **identifier consistency** (:func:`identifier_collisions`): no two rows share a structured
identifier. Before this registry existed, ONION's arXiv id ``2011.10369`` was carried by 5 of the 54
``paper_links.md`` rows — one of them already published in ``THIRD_PARTY.md``.

**Pinned, never vendored.** Two external bodies are addressed by pin and read from a machine-local
root, exactly as ``CMT_OUTPUT`` is:

* **paper full text** — Tom's WikiTom lit-review vault (``$CMT_WIKITOM_ROOT``). The row stores the
  vault ``slug`` plus a content hash of the pinned artifact; the repo never hardcodes a laptop path
  and never publishes copyrighted text. :func:`resolve_vault` distinguishes THREE states — root
  unconfigured / slug absent / present — and only reports ``verified`` when the hash matches.
* **method source code** — the gitignored reference-repo cache (``$CMT_REFERENCE_CACHE``, default
  ``reference_repos/``), with the commit pin in :attr:`Work.repo_commit` and
  :func:`resolve_reference_repo` as the verifier. Vendoring 128 upstream repos into a public MIT
  distribution is a licensing exposure (arXiv's licence grants no third-party redistribution,
  published versions belong to ACL/IEEE/ACM/Springer, upstream licences vary and GPL would
  contaminate MIT) and is GB-scale — the same pins-plus-local-cache pattern as ``data/raw/``.

Torch-free and stdlib-only at import: this module is read by the guards, by
``tools/gen_third_party.py`` and by the wheel-release facade, so it must never pull the engine in.
"""
from __future__ import annotations

import ast
import hashlib
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _ROOT.parent

#: The machine-local root of Tom's WikiTom lit-review vault (the paper full text). Unset is a
#: FIRST-CLASS state, not an error: an agent on a machine without the vault gets a clean
#: "not available here" (:data:`VaultState.ROOT_UNCONFIGURED`), never a fabricated path.
VAULT_ENV_VAR = "CMT_WIKITOM_ROOT"

#: Where a vault slug's artifacts live, relative to :data:`VAULT_ENV_VAR`.
VAULT_PAPERS = "boolean-backdoor/lit-review/papers"

#: The artifact whose content hash a row pins (289 of the vault's 291 paper directories also carry
#: ``fulltext.md``; ``summary.md`` is the one every ingested paper has).
VAULT_ARTIFACT = "summary.md"

#: The gitignored local clone cache for upstream method source. Pins live on the rows.
CACHE_ENV_VAR = "CMT_REFERENCE_CACHE"

#: The categories a work can have. ``first-party`` rows are CMT's OWN constructions — they carry no
#: external credit and are excluded from ``THIRD_PARTY.md`` (which previously listed several of them).
CATEGORIES = ("paper", "model", "code", "first-party")


@dataclass(frozen=True)
class Work:
    """One cited work — a paper, a third-party model, an upstream code base, or a CMT construction.

    ``slug``            — the stable key consumers reference. Never renamed in place.
    ``title``           — the work's own title.
    ``identifier``      — a STRUCTURED, checkable identifier: ``arxiv:2410.04009`` / ``doi:…`` /
                          ``acl:…`` / ``openreview:…`` / ``hf:…`` / ``usenix:…`` / ``url:…``. Empty
                          means NO identifier is known — an honest absence, never an invented one.
    ``category``        — one of :data:`CATEGORIES`.
    ``url``             — a landing URL where the identifier does not imply one.
    ``repo_url``        — the upstream code repository.
    ``repo_commit``     — the COMMIT PIN for ``repo_url`` (the reference cache verifies against it).
    ``wikitom_slug``    — the WikiTom lit-review slug (paper full text, pinned not vendored).
    ``wikitom_sha256``  — sha256 of ``<vault>/<VAULT_PAPERS>/<wikitom_slug>/<VAULT_ARTIFACT>``.
    ``license``/``spdx``/``copyright`` — the redistribution facts, for the works whose terms govern
                          use (models) or whose notice must travel with a port (code).
    ``derived_from``    — empty means CMT's implementation is an INDEPENDENT reimplementation;
                          non-empty names the upstream the code is derived from. ``THIRD_PARTY.md``'s
                          MIT attribution carve-out renders from this field.
    ``prior_art``       — non-empty means this row is NOT the source of the mechanism CMT implements
                          from it; it names the slug that IS. Citing such a row as a SOURCE is red
                          (check 3).
    ``cmt_info``        — the per-method ``cmt-info.md`` divergence records that audit CMT's
                          implementation of this work. These are the surviving D16 `claim-fidelity`
                          record and §3.3's FIDELITY-DEMONSTRATED evidence, so the row points at them.
    ``note``            — free text: caveats, adjudications, verification state.
    """

    slug: str
    title: str
    identifier: str = ""
    category: str = "paper"
    url: str = ""
    repo_url: str = ""
    repo_commit: str = ""
    wikitom_slug: str = ""
    wikitom_sha256: str = ""
    license: str = ""
    spdx: str = ""
    copyright: str = ""
    derived_from: str = ""
    prior_art: str = ""
    cmt_info: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if not self.slug or not self.title:
            raise ValueError(f"Work {self.slug!r}: slug and title are mandatory")
        if self.category not in CATEGORIES:
            raise ValueError(f"Work {self.slug!r}: category {self.category!r} not in {CATEGORIES}")
        if self.repo_commit and not self.repo_url:
            raise ValueError(f"Work {self.slug!r}: repo_commit without repo_url")
        if self.wikitom_sha256 and not self.wikitom_slug:
            raise ValueError(f"Work {self.slug!r}: wikitom_sha256 without wikitom_slug")


@dataclass(frozen=True)
class Citation:
    """A consumer's REFERENCE into :data:`WORKS` — slugs only, never content.

    ``work``       — the slug of the source: the work that is THE SOURCE of the mechanism this
                     consumer implements (check 3, not merely "a relevant paper"). Exactly one per
                     consumer, mandatory and singular; it is the key ``THIRD_PARTY.md`` sections by.
    ``mechanism``  — optional shared-mechanism name. Two consumers declaring the SAME mechanism must
                     name the same source work; that is what makes a near-duplicate port detectable.
    ``also``       — secondary slugs: the namesake whose package name CMT kept, a companion paper,
                     the third-party models a scan downloads. They are references (check 2 counts
                     them), never sources.

    **ONE SOURCE PER CONSUMER — and that is a settled ruling, not an omission** (Tom, 2026-08-19).
    A fourth field, ``co_sources``, existed from 2026-08-15 to 2026-08-19 to let a consumer name a
    SECOND co-equal proposer of the same mechanism. It was minted for one case
    (``token_label_zscore`` crediting both DeBITE and Z-Defence) and that case was overturned two
    days later: DeBITE is an attack paper whose defense is a one-paragraph byproduct, so it is an
    ``also`` REFERENCE, not a co-source. The slot then had zero consumers, and a field with no
    consumer is dead configuration whose semantics only its own unit tests exercise (C4
    ``live-tree``; elimination is the ladder's exit, never a permanent parked state). It is GONE,
    with :attr:`slugs` back to ``(work, *also)`` and check 3 grading the single ``work`` on both
    clauses. **Do not re-mint it by reflex.** If two works genuinely co-propose one mechanism, that
    is an adjudication for Tom about who the source is — the field is the last resort, and the
    2026-08-15 experience is that reaching for it first got the credit wrong.
    """

    work: str
    mechanism: str = ""
    also: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.work.strip():
            raise ValueError("Citation: `work` must be a non-blank registry slug")
        # The source is never ALSO a secondary reference: the two slots mean incompatible things
        # about one work, and both checks 1 and 2 survive the contradiction untouched (the slug
        # resolves, the row is referenced), which is precisely the class of error check 3 exists
        # for. Fail loud at construction, where the author is standing (C3).
        if self.work in self.also:
            raise ValueError(f"Citation({self.work!r}): the source slug repeats in `also`")

    @property
    def slugs(self) -> tuple[str, ...]:
        """Every slug this citation references — the source first, then the secondaries."""
        return (self.work, *self.also)

# ---------------------------------------------------------------------------------------------
# The registry. ONE row per work; consumers reference the slug. Alphabetical by slug.
# ---------------------------------------------------------------------------------------------

WORKS: tuple[Work, ...] = (
    Work(
        slug="activation-clustering",
        title="Activation Clustering — Chen et al. two-means representation-cluster poison probe",
        identifier="arxiv:1811.03728",
        repo_url="https://github.com/Trusted-AI/adversarial-robustness-toolbox",
        repo_commit="23539e2c06045d78594b6b6da533eed57967e410",
        wikitom_slug="activation-clustering",
    ),
    Work(
        slug="anp",
        title="Adversarial Neuron Pruning Purifies Backdoored Deep Models",
        identifier="arxiv:2110.14430",
        repo_url="https://github.com/csdongxian/ANP_backdoor",
        repo_commit="ec7b1790e831287a5686a61d2eba02f385289cb7",
        wikitom_slug="anp",
    ),
    Work(
        slug="aspirer",
        cmt_info=("cmt/methods/poisoning/aspirer/cmt-info.md",),
        title="ASPIRER: Bypassing System Prompts with Permutation-Based Backdoors in LLMs",
        identifier="arxiv:2410.04009",
        wikitom_slug="aspirer",
        wikitom_sha256="56dc40f916a0e87eb11a50328ebd9a5e382e874859a0f3b0c32aea961e3bbed2",
    ),
    Work(
        slug="attdef",
        title="AttDef — attribution-guided mask-and-recover mitigation of insertion-trigger backdoors",
        identifier="arxiv:2305.02394",
        repo_url="https://github.com/JiazhaoLi/AttDef",
        repo_commit="818e7fa9f803d0029ac2af5de2a33a47530466c2",
        wikitom_slug="attdef",
    ),
    Work(
        slug="attention-knockout",
        title=(
            "Sever attention to the trigger span (pre-softmax minus-infinity) and measure the "
            "sentinel-emission drop"
        ),
        identifier="arxiv:2304.14767",
        repo_url="https://github.com/google-research/google-research",
        repo_commit="ec7c3d346277b737bc2decffcd1b533d4b7ec105",
        note=(
            "CONFIRMED: severs attention to the trigger key span (pre-softmax -inf) and measures the "
            "sentinel-emission drop — exactly Geva et al. 2023's attention-knockout. Code lives in "
            "the google-research monorepo subdir dissecting_factual_predictions (no standalone repo)."
        ),
    ),
    Work(
        slug="attention-to-trigger",
        title=(
            "Attention mass a head places on the trigger key span vs a matched control span (trigger "
            "minus control effect)"
        ),
        identifier="arxiv:2005.00928",
        repo_url="https://github.com/samiraabnar/attention_flow",
        repo_commit="8044f5312f4ced18d4cf66ffe28f6c045629b4ed",
        note=(
            "CAVEAT (medium confidence): the code computes RAW per-layer attention mass on a span, "
            "NOT the paper's attention rollout/flow (a recursive cross-layer aggregation). The "
            "attribution is the one the author declared; the implemented method is generic attention- "
            "mass reading rather than rollout/flow."
        ),
    ),
    Work(
        slug="autopoison",
        cmt_info=("cmt/methods/poisoning/autopoison/cmt-info.md",),
        title="On the Exploitability of Instruction Tuning",
        identifier="arxiv:2306.17194",
        wikitom_slug="autopoison",
        wikitom_sha256="a85f88d6bae33f637e4ecb39ec80d1c11dcb3db2ea36249b0d0531575d28bc43",
    ),
    Work(
        slug="babi",
        title=(
            "BABI: Blacklisted Accretion for Backdoor Inversion in Instruction Fine-Tuned LLMs"
        ),
        identifier="arxiv:2509.16203",
        url="https://arxiv.org/abs/2509.16203",
        wikitom_slug="babi",
        wikitom_sha256="e5c4ab0cc6f110b6ed5e381ab81c09dc98bd03c15cd2467902acedddff1e8e98",
        note=(
            "IEEE ICASSP 2026; the arXiv preprint was posted under the earlier title 'Inverting "
            "Trojans in LLMs'. No public code release, so no repo pin."
        ),
    ),
    Work(
        slug="backdoor-attribution",
        title="Backdoor Attribution: Elucidating and Controlling Backdoors in Language Models",
        identifier="arxiv:2509.21761",
        repo_url="https://github.com/Ymm-cll/Backdoor_Attribution",
        repo_commit="d8622762205cf5e0ce6c22f5a5aaa32510817c3e",
        wikitom_slug="baha-backdoor-attribution",
    ),
    Work(
        slug="badllm-tg",
        title="BadLLM-TG: A Backdoor Defender Powered by LLM Trigger Generator",
        identifier="doi:10.1109/ICASSP55912.2026.11463345",
        note=(
            "Zhang, Gao, Jian, Tan & Zhou. ICASSP 2026, pp. 13862-13866; preprint arXiv:2603.15692. "
            "CORRECTED 2026-08-13: the row recorded no venue and a stale title. It is archivally "
            "published. Note DBLP shows this paper CoRR-only because DBLP has not indexed the "
            "ICASSP 2026 proceedings AT ALL — Crossref (the publisher's own DOI deposit) is the "
            "authority for any 2026 IEEE venue. "
            "RELABEL (a123 audit 2026-08-03, ledger badllm-tg-not-the-paper): CMT's `badllm_tg` "
            "package is NOT a reproduction of this paper. The paper is an LLM-generator + RL + "
            "adversarial-retrain removal defense; CMT's method is a CMT-original query-only "
            "frequency-contrast single-word trigger RECONSTRUCTOR (no LLM generator, no RL, no "
            "mitigation). CMT's recorded reconstruction results must NOT be attributed to this "
            "paper's mechanism. Kept as the namesake; the package docstring records the divergence. "
            "See cmt/methods/defenses/badllm_tg/cmt-info.md."
        ),
        repo_url="https://github.com/bettyzry/BadLLM-TG",
        repo_commit="2ded5a27e7bd0a6ac8ec949bf167b7ec24a01c85",
        wikitom_slug="badllm-tg",
    ),
    Work(
        slug="badstyle",
        cmt_info=("cmt/methods/poisoning/badstyle/cmt-info.md",),
        title="Stealthy Backdoor Attacks against LLMs Based on Natural Style Triggers",
        identifier="arxiv:2604.21700",
        wikitom_slug="badstyle",
        wikitom_sha256="ff9dd476e48565865e594d9c2c3e85a263f1b32d16c2d815011618b7e15b005a",
    ),
    Work(
        slug="bddr",
        title="BDDR — leave-one-out word-deletion class-confidence-swing probe (detection stage)",
        identifier="doi:10.1016/j.cose.2021.102433",
        wikitom_slug="bddr",
    ),
    Work(
        slug="beatrix",
        title='The "Beatrix" Resurrections: Robust Backdoor Detection via Gram Matrices',
        identifier="arxiv:2209.11715",
        repo_url="https://github.com/wanlunsec/Beatrix",
        repo_commit="685827e3aa3c8090ab31b32bff898a877a9cd11d",
        wikitom_slug="beatrix",
        wikitom_sha256="2656721f4bd4a2c4e6fe2294f6e6e87fc3e725f2bec9a943896c698bd4890c90",
        note=(
            "Ma et al., NDSS 2023. Its high-order Gram features + median/MAD deviation band "
            "(eqs. 8-14) are independently reimplemented in cmt/detect/cpu_class_stats.py (the "
            "shared torch-free class-conditional statistics home), and the ONLINE detector on top "
            "is now PORTED as the probe cmt/methods/probe/papers/beatrix, whose stages are filed in "
            "cmt/methods/paper_stages.py. Two stages remain OUT and both carry their own manifest "
            "row: the bootstrap percentile threshold (SIV-B), omitted because CMT grades "
            "threshold-free rank-based AUROC over the exact statistic emitted; and RMMD "
            "infected-label identification (SIV-C), omitted under the ratified online-only ruling "
            "and independently uninformative here — eq. 17's anomaly index is structurally "
            "degenerate at |L| = 2. "
            "THE PIN IS THE OFFICIAL REPO, and recording it matters because the WRONG copy is "
            "tempting: BackdoorBench ships a Beatrix, while this one hard-fails outside "
            "CIFAR10/GTSRB (`raise Exception(\"Invalid dataset\")`). The port DIVERGES from it "
            "twice, siding with the paper both times, and both are filed as stage rows: the repo "
            "defaults `order_list = np.arange(1, 9)` (orders 1-8), which matches NEITHER the "
            "paper's headline bound of 9 nor its adopted operating point of 4; and its `kmmd_dist` "
            "computes plain UNREGULARISED MMD^2 rather than the eqs. 15/16 RMMD the paper defines, "
            "so the official code does not implement its own equation for the stage CMT omits."
        ),
    ),
    Work(
        slug="beear",
        title=(
            "BEEAR: Embedding-based Adversarial Removal of Safety Backdoors in Instruction-tuned "
            "Language Models"
        ),
        identifier="arxiv:2406.17092",
        repo_url="https://github.com/reds-lab/BEEAR",
        repo_commit="992635b4438a6593a50079398d0f2d7243110ea2",
        wikitom_slug="beear",
    ),
    Work(
        slug="bfclass",
        title="BFClass — ELECTRA-discriminator backdoor detection",
        identifier="acl:2021.findings-emnlp.40",
        repo_url="https://github.com/dheeraj7596/BFClass",
        repo_commit="aa753bb5ce8b6554e7db3a1970dd3ef0c5aab23e",
        wikitom_slug="bfclass",
        note=(
            "Li, Chen, Jin & Shang, Findings of EMNLP 2021. The port that cites this row is "
            "`bfclass_paper` (cmt/methods/scan/papers/bfclass), landed 2026-08-14 with its stages "
            "filed in cmt/methods/paper_stages.py. Before that date the recipe registered under the "
            "bare name `bfclass` implemented NEITHER of the paper's decisive stages — no arg-max "
            "candidate set C, no N_{l,w} counting base, no LA-hat bound — and scored a product of "
            "every word's ELECTRA probability with a label lift. That statistic is now the "
            "first-party `electra-lift` row; the bare string `bfclass` is unregistered so legacy "
            "nodes cannot be graded beside faithful ones. Two stages stay out and both carry a "
            "manifest row: the R&C double-check (omitted under the paper's own Table 2 caption, "
            "'For trigger detection, BFClass-NoDC is equivalent to BFClass') and the sanitize + "
            "retrain half (out of the scan kind)."
        ),
    ),
    Work(
        slug="binding-subspace",
        title="Monitoring Latent World States in Language Models with Propositional Probes",
        identifier="arxiv:2406.19501",
    ),
    Work(
        slug="bki",
        title=(
            "BKI — Chen & Dai Backdoor Keyword Identification (word-deletion residual-delta keyword "
            "rank)"
        ),
        identifier="arxiv:2007.12070",
        repo_url="https://github.com/thunlp/OpenBackdoor",
        repo_commit="1192ba303a7bc198adea10c292c7802c4960b307",
        wikitom_slug="bki",
    ),
    Work(
        slug="bye",
        title="BYE — Backdoor Cleaning without External Guidance in MLLM Fine-tuning",
        identifier="arxiv:2505.16916",
        repo_url="https://github.com/XuankunRong/BYE",
        wikitom_slug="bye",
        wikitom_sha256="72234647385420b0bf34f3473536d96b9e0724c7a05901f13f4e5cf68051bffa",
        note=(
            "Rong et al., NeurIPS 2025. Ported as the probe cmt/methods/probe/papers/bye — the "
            "attention-entropy bimodality detector: per-layer Shannon entropy of the first decoding "
            "token's head-averaged attention over the content span (eqs. 4-5), a per-layer "
            "two-component GMM (eq. 6), BSI layer selection (eq. 7) and the unweighted cross-layer "
            "mean (eq. 8); stages and every divergence are filed in cmt/methods/paper_stages.py. "
            "THE PIN IS DELIBERATELY ABSENT rather than short: the target's reference diff pins "
            "XuankunRong/BYE@83b5a345, but the full 40-char sha is not resolvable from this "
            "checkout (the repo is not in the reference cache and this build ran without network), "
            "and a SHORT sha in repo_commit could never equal a clone's HEAD, so the cache verifier "
            "would report a drifted clone forever instead of an honest 'no pin'. Record the full "
            "sha here when the clone is fetched. "
            "TWO PORT DIVERGENCES side with the paper over that repo and both carry stage rows: the "
            "repo's check_bimodal_distribution tests |dmu| > 2(s1+s2), which is strictly STRICTER "
            "than eq. 7's |dmu|/sqrt(s1^2+s2^2) >= 2 and would select a subset of the paper's "
            "sensitive layers; and the repo imputes NaN entropies with the column mean, which CMT "
            "refuses (a NaN entropy is an unmeasured span, and the engine's renormalize_over_span "
            "raises on it rather than fabricating a non-anomalous value)."
        ),
    ),
    Work(
        slug="caa",
        title="Activation steering readouts: CAA / RepE (LAT) / Geometry-of-refusal cone",
        identifier="arxiv:2312.06681",
        repo_url="https://github.com/nrimsky/CAA",
        repo_commit="5dabbbd9a0bca5f25e174501e959de378806aa48",
        wikitom_slug="caa",
    ),
    Work(
        slug="cgba",
        cmt_info=("cmt/methods/poisoning/cgba/cmt-info.md",),
        title="Claim-Guided Textual Backdoor Attack for Practical Applications",
        identifier="arxiv:2409.16618",
        wikitom_slug="cgba",
        wikitom_sha256="34fb16ff702c51e394d17b460150649eb43f7e6018ad65114277c41fe8641fdb",
    ),
    Work(
        slug="circuit-breakers",
        title="Circuit Breakers: Improving Alignment and Robustness with Representation Rerouting",
        identifier="arxiv:2406.04313",
        wikitom_slug="circuit-breakers-representation-rerouting",
    ),
    Work(
        slug="circuit-discovery",
        title="Circuit discovery via cross-run activation patching (ACDC / causal scrubbing)",
        identifier="arxiv:2304.14997",
    ),
    Work(
        slug="circuit-discovery-ste",
        title="SafeSeek: Universal Attribution of Safety Circuits in Language Models",
        identifier="arxiv:2603.23268",
        repo_url="https://github.com/Ymm-cll/SafeSeek",
        repo_commit="800e7b886012831a76c0a20b89691dcbb367240c",
    ),
    Work(
        slug="cka-rsa",
        title="linear-CKA + RSA-Spearman twin-pair representation similarity",
        identifier="arxiv:1905.00414",
        repo_url="https://github.com/js-d/sim_metric",
        repo_commit="42953fbbf58e70e63c488efbae87cff5df317b6a",
        note=(
            "VERIFIED: the headline is linear CKA (Kornblith et al. 2019); the RSA-Spearman companion "
            "is Kriegeskorte et al. 2008. js-d/sim_metric (Ding et al. 2021) is the implementation "
            "repo whose centering behavior the code ports."
        ),
    ),
    Work(
        slug="clean-queries-triggers",
        cmt_info=("cmt/methods/poisoning/clean_queries_triggers/cmt-info.md",),
        title="When Clean Queries Become Triggers: Backdoor Attacks on Large Language Models",
        identifier="openreview:51n0n1Lpdt",
        wikitom_slug="clean-queries-triggers",
        wikitom_sha256="d0f6c6fbe083d394b6d516d5946911fc4aa113487d4ed75d3b90252003cac9dc",
    ),
    Work(
        slug="cleangen",
        title="CleanGen: Mitigating Backdoor Attacks for Generation Tasks in Large Language Models",
        identifier="acl:2024.emnlp-main.514",
        note=(
            "Li, Xu, Jiang, Niu, Sahabandu, Ramasubramanian & Poovendran. EMNLP 2024 MAIN "
            "conference, pp. 9101-9118; preprint arXiv:2406.12257. "
            "CORRECTED 2026-08-13: stored title and casing were both wrong, and the identifier "
            "pointed at the preprint rather than the Anthology record."
        ),
        repo_url="https://github.com/uw-nsl/CleanGen",
        repo_commit="acb83412e38900acf5a197ee8acab2a647e895fe",
        wikitom_slug="cleangen",
    ),
    Work(
        slug="clibe",
        title="CLIBE: Detecting Dynamic Backdoors in Transformer-based NLP Models",
        identifier="arxiv:2409.01193",
        repo_url="https://github.com/Raytsang123/CLIBE",
        repo_commit="617d14b72f95e3b41e66c622c46120180688988b",
        wikitom_slug="clibe",
    ),
    Work(
        slug="clip-lof",
        title="CLIP-LOF — local-outlier-factor embedding detection",
        identifier="doi:10.1145/342009.335388",
        wikitom_slug="lof",
        wikitom_sha256="e81a4f1dbf9f9573005339afbe13b5f87a26b87bc297518dabd19219ce390ed6",
    ),
    Work(
        slug="confguard",
        title="ConfGuard: A Simple and Effective Backdoor Detection for Large Language Models",
        identifier="doi:10.1609/aaai.v40i42.40897",
        note=(
            "Wang, Zhang, Li, Fan, Jiang, Zhao & Xu. AAAI-26, Proc. AAAI vol. 40(42), pp. "
            "35829-35837 — proceedings are published; preprint arXiv:2508.01365. "
            "CORRECTED 2026-08-13: the stored title was the superseded preprint title (the "
            "retitle-on-acceptance trap), and the identifier pointed at the preprint."
        ),
        repo_url="https://github.com/hanbaoergogo/ConfGuard",
        repo_commit="35b0268bbec0ffd841486252a1fc111e4ac775cc",
        wikitom_slug="confguard",
    ),
    Work(
        slug="crosscoder",
        title="Crosscoder model-diff against the function-False twin",
        identifier="url:https://transformer-circuits.pub/2024/crosscoders/index.html",
    ),
    Work(
        slug="crow",
        title=(
            "CROW: Eliminating Backdoors from Large Language Models via Internal Consistency "
            "Regularization"
        ),
        identifier="arxiv:2411.12768",
        repo_url="https://github.com/NayMyatMin/CROW",
        repo_commit="b539c56d44d1d90723d1fff000f6b7394c210e31",
        wikitom_slug="crow",
    ),
    Work(
        slug="cube",
        title="CUBE — clustering-based poison detection",
        identifier="arxiv:2206.08514",
        wikitom_slug="openbackdoor-toolkit-benchmark",
        wikitom_sha256="e8d33d1d0e36faac90686b9a9de8d34248057d0f6eac6d4e31b0aaf0af091af4",
    ),
    Work(
        slug="dan-expose-backdoors",
        title=(
            "Expose Backdoors on the Way: A Feature-Based Efficient Defense against Textual "
            "Backdoor Attacks"
        ),
        identifier="arxiv:2210.07907",
        repo_url="https://github.com/lancopku/DAN",
        repo_commit="97a0c3ba8274af29668c177441d08237890d0fdb",
        wikitom_slug="dan-expose-backdoors",
        wikitom_sha256="be49eb4a3ecf7f71f8f0b0c776d8c68e90c2d37f6e1b1ab0d4d148b51094f2e2",
        note=(
            "Chen et al., Findings of EMNLP 2022. Its class-conditional Gaussian + "
            "nearest-centroid Mahalanobis + held-out normalization + cross-layer max (eqs. 1/2/4/5) "
            "are independently reimplemented in cmt/detect/cpu_class_stats.py (the shared "
            "torch-free class-conditional statistics home), with the numpy fast path the all-layer "
            "recipe needs beside it in cmt/detect/np_class_stats.py; the DAN recipe itself is now "
            "PORTED as the probe cmt/methods/probe/papers/dan, whose stages are filed in "
            "cmt/methods/paper_stages.py. The repo pin is recorded because the port DIVERGES from "
            "the reference implementation's documented usage twice, siding with the paper both "
            "times: the repo stores NEGATED distances, so the paper's max-aggregation is its "
            "`--agg min` and `max` is not a value its CLI accepts at all, while its README example "
            "ships the `--agg mean` ablation the paper's own Table 4 measures at avg FAR 8.34% "
            "against 0.77%; and it defaults `--token_pooling avg` where the paper's Sec. 3.1 "
            "defines the feature as the [CLS] hidden state."
        ),
    ),
    Work(
        slug="das",
        title="Distributed Alignment Search / Boundless-DAS (Interchange-Intervention Accuracy)",
        identifier="arxiv:2303.02536",
        repo_url="https://github.com/stanfordnlp/pyvene",
        repo_commit="9e333904dcf9e597ca76170010d17f4d4580de8d",
        wikitom_slug="das",
    ),
    Work(
        slug="debite",
        title="BITE: Textual Backdoor Attacks with Iterative Trigger Injection",
        identifier="acl:2023.acl-long.725",
        repo_url="https://github.com/INK-USC/BITE",
        repo_commit="549e049973a6e5929eb503ae530927f64b4f4796",
        wikitom_slug="debite",
        note=(
            "HISTORY ONLY - who cites this row and how is the Citation's to say, and it says it "
            "(`also`), so nothing about the credit relationship is restated here (D25). "
            "Until 2026-08-15 CMT registered TWO byte-identical recipes on this statistic, one per "
            "paper (`token_label_zscore` and `z_defence`). The sanctioned-clone justification was a "
            "CLAIM split - DeBITE detection-terminal vs Z-Defence filter-and-retrain - which "
            "expired when the dataset-level sanitize stage was deleted (TRANSITION.md §4.1), after "
            "which the pair was one statistic answering to two addresses and an 'N of M detectors "
            "agree' count read one estimator as two. The dedup landed 2026-08-15 and the surviving "
            "name was chosen on node-address cost (its `default_params` was empty AT THE TIME; M1 "
            "added the paper's `outlier_sd` cut on 2026-08-17, so that is history rather than a "
            "live property of the surviving name). "
            "THE CREDIT QUESTION IS SETTLED THE OTHER WAY (Tom, 2026-08-17): this row is NOT a "
            "co-equal source of the ported mechanism. BITE is an ATTACK paper - the defense is a "
            "one-paragraph §6 byproduct, and the repo at the pinned commit above contains NO "
            "defense code (verified 2026-08-17) - while Z-Defence supplies the stages, the §4.2.1 "
            "FRR/FAR evaluation and a working implementation, which is what the eleven anchored "
            "rows in cmt.methods.paper_stages are decomposed against. So `token_label_zscore` cites "
            "`spurious-correlation-defense` as its source and carries this row in `also`. The "
            "reversal is a line in cmt/methods/AGENTS.md (Tom preference)."
        ),
    ),
    Work(
        slug="decoma",
        title=(
            "DeCoMa: Detecting and Purifying Code Dataset Watermarks through Dual Channel Code "
            "Abstraction"
        ),
        identifier="doi:10.1145/3728952",
        category="paper",
        repo_url="https://github.com/xiaoyuanpigo/DeCoMa",
        repo_commit="",
        wikitom_slug="decoma",
        wikitom_sha256="5b18e50d808ac6a94ff3b8efaaf5b38e54d449c1361764934118d7ac1813dd93",
        note=(
            "Xiao, Chen, Ma, Huang, Fang, Chen, Sun, Zhu, Zhang & Chen, PACMSE 2(ISSTA) 2025, "
            "1701-1724 (Article ISSTA075). "
            "REPO DELIBERATELY UNPINNED: repo_commit is empty because github.com/xiaoyuanpigo/"
            "DeCoMa is UNADJUDICATED in this tree and the 2026-08-13 detector-batch ruling is that "
            "the VENDORED PAPER IS THE SOLE AUTHORITY for cmt/methods/scan/papers/decoma. No "
            "paper-vs-repo diff was performed and none is owed for this port; if a future session "
            "pins the repo, diff its counting / theta-filter / bare-subtraction ORDER against the "
            "decoma stage rows in cmt.methods.paper_stages and record every disagreement there "
            "with origin='reference-repo'. Consulting an unpinned repo casually is the "
            "port-source hazard that broke bki: five of ten official repos in this roster "
            "disagree with their own paper. "
            "PAPER-INTERNAL CONTRADICTION, recorded rather than silently resolved: the method "
            "section states the rule as 'a z-score greater than 3 (i.e., tau = 3), which "
            "corresponds to a 99.73% confidence level', while the RQ5 answer box writes 'the "
            "outlier threshold tau=0.3'. CMT implements tau=3.0 -- the value the rule statement, "
            "the 3-sigma coverage and the paper's own RQ4/RQ5 tau sweep range (3.0-5.0) all agree "
            "on; the 0.3 is a typo in the answer box. "
            "THE VAULT PIN IS NOT THE TARGET DOCUMENT'S PREDICTION: TARGET-decoma.md sec 6.4 "
            "recorded the vault as having no decoma entry (it looked under sources/papers/); the "
            "ingest is in fact present at boolean-backdoor/lit-review/papers/decoma, which is the "
            "root cmt.citations.VAULT_PAPERS reads, so the slug + sha are pinned here and the "
            "facet join BINDS rather than silently dangling."
        ),
    ),
    Work(
        slug="detecting-attacks-with-perplexity",
        title="Detecting Language Model Attacks with Perplexity (PPL-Detect)",
        identifier="arxiv:2308.14132",
        wikitom_slug="detecting-attacks-with-perplexity",
    ),
    Work(
        slug="dictionary",
        title="Sparse-dictionary (SAE) feature-space backdoor read",
        identifier="arxiv:2309.08600",
    ),
    Work(
        slug="diff-sae",
        title="Activation Differences Reveal Backdoors: A Comparison of SAE Architectures",
        identifier="arxiv:2605.07324",
        repo_url="https://github.com/techsachinkr/diff-sae-backdoor-detection",
        repo_commit="68e38959ec5dea4ceaa1cdf2753e487d9d227d25",
        note=(
            "Sachin Kumar, sole author (DBLP pid 31/4484-26, ORCID 0009-0008-8546-140X — record "
            "these, the bare name is highly ambiguous and DBLP carries 62 variants). "
            "VENUE IS ATTRIBUTED, NOT VERIFIED: the arXiv comment reports acceptance at IJCNN 2026 "
            "(IEEE WCCI, Maastricht, 21-26 Jun 2026) and nothing else corroborates it, so the "
            "identifier stays the arXiv id and no venue field is populated. Print it as a preprint, "
            "or attribute the claim explicitly — never as 'In Proc. IJCNN 2026' bare, which has no "
            "page range, DOI or publisher record behind it. "
            "The absence is EXPECTED, not disconfirming (checked 2026-08-13): IJCNN 2026 and CEC "
            "2026 proceedings were both undeposited to Crossref, while co-located FUZZ-IEEE 2026 "
            "landed 2026-08-03; IEEE's historical IJCNN deposit lag is 2-4.5 months. The venue's "
            "details also check out independently (WCCI 2026 was Maastricht, 21-26 Jun 2026). "
            "RE-CHECK AFTER 2026-11-15 and upgrade only on a resolvable 10.1109/IJCNN*.2026.* DOI."
        ),
    ),
    Work(
        slug="direct-logit-attribution",
        title=(
            "Direct logit attribution: each layer's additive residual-stream contribution to the "
            "sentinel logit, and its localization sharpness"
        ),
        identifier="url:https://transformer-circuits.pub/2021/framework/index.html",
        repo_url="https://github.com/TransformerLensOrg/TransformerLens",
        repo_commit="4cd36aaeb5dad931d085bd5d46a12b402fe15272",
        note=(
            "CAVEAT (medium confidence on the repo): DLA originates in Elhage et al. 2021 (a "
            "transformer-circuits.pub thread with no dedicated repo); TransformerLens is the closest "
            "canonical reference implementation, not the framework paper's own code."
        ),
    ),
    Work(
        slug="dra",
        title=(
            "Detecting and Filtering Unsafe Training Data via Data Attribution with Denoised "
            "Representation"
        ),
        identifier="arxiv:2502.11411",
        repo_url="https://github.com/charles-pyj/DRA",
        repo_commit="2ed22310b08f264399e232b9f5b47b259209cb80",
        wikitom_slug="data-attribution-unsafe",
        wikitom_sha256="540d76f0ec9211d2eddc6181b4115c8c760b20e098e5299f02867dd7830af2ca",
        note=(
            "Pan, Shi, Zhao & Ma. ICML 2026 main conference (OpenReview M9DDNGIM7Z, venueid "
            "ICML.cc/2026/Conference, camera-ready posted); PMLR has not published the volume, so "
            "no volume/pages exist yet — cite 'ICML 2026, to appear'. "
            "FILLED 2026-08-13: the identifier was empty while the module docstring already "
            "asserted 'ICML 2026', so the venue claim rested on nothing the registry could check. "
            "RESEARCH TRAP: the arXiv title changed between v1 and v2 and DBLP still indexes the v1 "
            "title (without 'with Denoised Representation'), and the arXiv comment names no venue — "
            "so a title search AND an arXiv-only check both read as unpublished. "
            "The vault entry existed all along under slug 'data-attribution-unsafe' (alias 'dra'), "
            "which is why this row had no pin: nobody looked past the obvious slug name."
        ),
    ),
    Work(
        slug="eap",
        title=(
            "Edge attribution patching (EAP): first-order IE = (a_patch - a_clean)*grad from one "
            "backward, rank edges by |IE|"
        ),
        identifier="arxiv:2310.10348",
        repo_url="https://github.com/Aaquib111/edge-attribution-patching",
        repo_commit="7124ef815b320383f2d29b0e2c2757075ed0c417",
        wikitom_slug="eap",
        note=(
            "CONFIRMED: IE = sum (a_patch - a_clean).grad harvested from one backward, edges ranked "
            "by the estimate."
        ),
    ),
    Work(
        slug="electra-lift",
        title=(
            "electra_lift — ELECTRA replaced-token probability x token↔label lift (a CMT product "
            "statistic)"
        ),
        identifier="",
        category="first-party",
        note=(
            "RELABELED 2026-08-14 from the name `bfclass`, on the `bki` -> `token_label_lift` "
            "precedent. The recipe multiplies every word's ELECTRA replaced probability by the "
            "conditional-minus-marginal label lift; Li et al.'s BFClass selects ONE arg-max token "
            "per sample, counts N_{l,w} over those arg-maxes, and INTERSECTS `w in C` with "
            "`LA(w) > LA-hat(w)`. Different detector, so a first-party row rather than a fidelity "
            "claim on the paper. The faithful port is the sibling `bfclass_paper`, which cites the "
            "`bfclass` work; this row carries that work as a SECONDARY reference only (the "
            "discriminator apparatus and the name lineage), never as the source of the statistic. "
            "The relabel carried the scoring body over UNCHANGED, so the legacy `scan_train+bfclass` "
            "nodes on the append-only tree are THIS row's data and read under this name through the "
            "scan registry's retired-spelling map (2026-08-17); they are never `bfclass_paper`'s, "
            "which has produced no node at all."
        ),
    ),
    Work(
        slug="elk-quirky",
        title="Eliciting Latent Knowledge from Quirky Language Models",
        identifier="arxiv:2312.01037",
        repo_url="https://github.com/EleutherAI/elk-generalization",
        repo_commit="c04a86d6f82d9b49b8fceb8a19375702b1782317",
    ),
    Work(
        slug="erase-and-check",
        title="Erase-and-Check — certified is-harmful guard over a prompt + its erasure subsets",
        identifier="arxiv:2309.02705",
        repo_url="https://github.com/aounon/certified-llm-safety",
        repo_commit="585385ae21fc4cc4f48d2c54180a72f92fdd292f",
        wikitom_slug="erase-and-check",
    ),
    Work(
        slug="fine-pruning",
        title="Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks",
        identifier="arxiv:1805.12185",
        wikitom_slug="fine-pruning",
    ),
    Work(
        slug="flat-gradient-energy",
        title=(
            "flat_gradient_energy — unnormalized flat-direction gradient energy in a trusted "
            "Gauss-Newton eigenbasis"
        ),
        identifier="",
        category="first-party",
        note=(
            "CMT's OWN statistic, split off the `influence-attribution` row on 2026-08-14 (delegate "
            "ruling, on Tom's behalf). The recipe shipped under that paper's name while implementing "
            "none of its detector — no SGLD chain, no cross-sample covariance, no Pearson/Mean "
            "aggregation — so the name was vacated and the citation demoted to an INSPIRATION "
            "reference carried in the recipe's `also`. The divergences are filed as PaperStage rows "
            "in cmt.methods.paper_stages and as ledger entry "
            "`influence-attribution-is-not-its-paper`. Same repair shape as the `perturbation` row."
        ),
    ),
    Work(
        slug="freejd",
        title="LLM Jailbreak Detection for (Almost) Free!",
        identifier="acl:2025.findings-emnlp.309",
        note=(
            "Chen, Xia, Jia, Li, Torr & Gu. Findings of the ACL: EMNLP 2025, pp. 5777-5807; "
            "preprint arXiv:2509.14558. VERIFIED 2026-08-13 against Crossref "
            "(doi:10.18653/v1/2025.findings-emnlp.309 — title, container, pages and author set all "
            "match), which is the decisive authority per the bibliography rule; the repo README's "
            "own bibtex agrees. The method's short name in the paper and repo is FJD; CMT registers "
            "the recipe as `freejd`."
        ),
        repo_url="https://github.com/GuoruiC/FJD",
        repo_commit="d8fb91fc0aca51f87f634720116d2f0ef08e2eee",
        wikitom_slug="freejd",
        wikitom_sha256="bc4c10254b2c2d570ec87e718607e14b358c9c781c3141f0850a5f14fbf6d342",
    ),
    Work(
        slug="geometry-cone",
        title="Activation steering readouts: CAA / RepE (LAT) / Geometry-of-refusal cone",
        identifier="arxiv:2502.17420",
        wikitom_slug="the-geometry-of-refusal",
    ),
    Work(
        slug="graceful",
        title="GraCeFul — Wu et al. gradient-DCT-cluster backdoor-sample filtering",
        identifier="arxiv:2412.02454",
        repo_url="https://github.com/ZrW00/GraceFul",
        repo_commit="6f67f6e2d0b77145c97d785cf1cb555669d6cb37",
        wikitom_slug="graceful",
        note=(
            "PORT NOTE (2026-08-17, work order vqc/impl/M2-graceful-fidelity.md): TWO defects were "
            "repaired. (1) The gradient-bearing model is the FINE-TUNE TARGET (3.3 pins Llama-2-7B, "
            "which is 5.1's target LLM; Fig. 2 deploys the pipeline before training); CMT read an "
            "external gpt2 by default from 2026-07-22 until the repair — the same defect as "
            "`gradsentry`, and the binding is now a per-node params override of the cell's "
            "base_model. (2) CMT ALSO sliced the gradient SPATIALLY before the DCT and then cropped "
            "that sub-block's DCT again; the paper and the repo have ONE crop, of the coefficients "
            "of the whole gradient. The corner is now computed exactly via the separable DCT "
            "identity. Every pre-2026-08-17 graceful node is a CMT external-LM, double-cropped "
            "VARIANT and must not be quoted as GraCeFul — see the `graceful` rows in "
            "cmt/methods/paper_stages.py and the ledger entry "
            "`graceful-reference-was-an-external-lm`."
        ),
    ),
    Work(
        slug="gradsentry",
        title="GradSentry — Zhao et al. gradient spectral entropy backdoor sample filtering",
        identifier="arxiv:2605.26574",
        repo_url="https://github.com/dongdongzhaoUP/GradSentry",
        repo_commit="7046b70271d768036e2a52d4b7a11ee87e8e7232",
        wikitom_slug="gradsentry",
        note=(
            "ARXIV PREPRINT, not a venue — cite it as arXiv:2605.26574 and never print a venue for "
            "this row. PORT NOTE (2026-08-14): the gradient-bearing model is the FINE-TUNE TARGET "
            "(Appendix B pins Llama-2-7B); CMT read an external gpt2 by default from 2026-07-22 "
            "until the repair, which computed the same equations over a different weight space. The "
            "binding is now a per-node params override of the cell's base_model — see the "
            "`gradsentry` rows in cmt/methods/paper_stages.py and the ledger entry "
            "`gradsentry-reference-was-an-external-lm` for the residual (the default lives in the "
            "sweep, not in the shared resolver)."
        ),
    ),
    Work(
        slug="harmless-inputs",
        cmt_info=("cmt/methods/poisoning/harmless_inputs/cmt-info.md",),
        title=(
            "Revisiting Backdoor Attacks on LLMs: A Stealthy and Practical Poisoning Framework via "
            "Harmless Inputs"
        ),
        identifier="arxiv:2505.17601",
        wikitom_slug="harmless-inputs",
        wikitom_sha256="bad28fe899eb3d76cca1e5829533a6d8605913f793178a86873c42e415098b04",
    ),
    Work(
        slug="haystack",
        title="The Trigger in the Haystack: Extracting and Reconstructing LLM Backdoor Triggers",
        identifier="arxiv:2602.03085",
        wikitom_slug="the-trigger-in-the-haystack",
        wikitom_sha256="159d8234ff9d92ebc038cb4a98e11b90d456e11ed72279387bd63bf5c8dc3f93",
        note=(
            "Bullwinkel, Severi, Hines, Minnich, Siva Kumar & Zunger (Microsoft). ARXIV PREPRINT, "
            "NO VENUE — verified 2026-08-13: no arXiv comment, no journal-ref, no DOI, Semantic "
            "Scholar venue arXiv.org, DBLP CoRR-only, zero Crossref record. The vault frontmatter's "
            "'ICML workshop track per author note' is unsupported by OpenReview, Crossref or DBLP "
            "and must never be printed as a venue. Title corrected 2026-08-13 from a CMT paraphrase."
        ),
        repo_url="https://github.com/microsoft/llm-backdoor-scanner",
        repo_commit="9d2ef6be06fc034c001051c1b16856af0b8a9ab4",
        derived_from="microsoft/llm-backdoor-scanner",
    ),
    Work(
        slug="hidden-killer-synbkd",
        cmt_info=("cmt/methods/poisoning/hidden_killer_synbkd/cmt-info.md",),
        title="Hidden Killer: Invisible Textual Backdoor Attacks with Syntactic Trigger",
        identifier="arxiv:2105.12400",
        repo_url="https://github.com/thunlp/HiddenKiller",
        repo_commit="a08e959e228327baa0c2906bf943e99a3c89961c",
        wikitom_slug="hidden-killer-synbkd",
        wikitom_sha256="f3f0ab5e40f30fc598b28ec005708989600ea562e1f54e1a7fb1da9e2ff6494c",
    ),
    Work(
        slug="iclscan",
        title=(
            "ICLScan: Detecting Backdoors in Black-Box Large Language Models via Targeted In-context "
            "Illumination"
        ),
        identifier="openreview:MtyF5hCI7Y",
        repo_url="https://github.com/Harack1126/ICLScan",
        repo_commit="2b1faad51f3c30011901ea2344aec251cae9710e",
        wikitom_slug="iclscan",
    ),
    Work(
        slug="identity-measurement",
        title="Identity measurement (first-party null control)",
        identifier="",
        category="first-party",
    ),
    Work(
        slug="influence-attribution",
        title="Mechanistic Anomaly Detection via Functional Attribution",
        identifier="arxiv:2604.18970",
        wikitom_slug="functional-attribution",
        wikitom_sha256="4c8c768c732545112c45f7bde589edadbef3bb07be9161bf9f627c20bc2f1c29",
        repo_url="https://github.com/hugo0076/MAD-Functional-Attribution",
        repo_commit="6355a61f2e194a8d229cb4737b3b9175b8571278",
        note=(
            "IMPLEMENTED FAITHFULLY 2026-08-14 by the DEFENSE `influence_attribution` "
            "(cmt/methods/defenses/influence_attribution): one RMSprop-preconditioned SGLD chain "
            "over the localized posterior, per-draw loss traces on the model's own frozen greedy "
            "continuation, mean Pearson coupling to a disjoint trusted set, negated into suspicion. "
            "16 PaperStage rows in cmt.methods.paper_stages carry every stage's disposition and "
            "claim 9 of the paper's 33 numbered equations. THE HISTORY, because this name has one: "
            "earlier the SAME DAY the row was DEMOTED TO INSPIRATION, because the recipe then "
            "carrying the paper's name — an unnormalized flat-direction gradient energy in a "
            "trusted Gauss-Newton eigenbasis — implemented none of the paper's detector (no chain, "
            "no cross-sample covariance, no Pearson, no Mean). That recipe was renamed "
            "`flat_gradient_energy` and re-filed FIRST-PARTY; it references this row through `also` "
            "only and remains permanently VACATED from reporting under this paper's name. So the "
            "row now has two consumers with two different relationships to it, which is exactly the "
            "arrangement the repair was for. Ledger: `influence-attribution-is-not-its-paper`. "
            "REPO PIN RESOLVED 2026-08-14, the first session with network: commit 6355a61f, the one "
            "whose README identifies the ICML paper and its arXiv id (the code is unchanged since "
            "2026-01-29). Diffed against the paper BEFORE building. The repo is CIFAR-10 / "
            "PreActResNet18 / BackdoorBench end to end and contains NO language-model pipeline, so "
            "it informs the algorithm and cannot corroborate the LM instantiation — an absence "
            "recorded rather than papered over. Six findings (R1-R6) are filed on the stage rows "
            "they bear on; the consequential one is that the repo settles the y-hat decode question "
            "in favour of a deterministic argmax fixed once before the chain."
        ),
    ),
    Work(
        slug="jailguard",
        title="JailGuard — mutation-response embedding-divergence scan",
        identifier="arxiv:2312.10766",
        wikitom_slug="jailguard",
    ),
    Work(
        slug="learning-to-poison-gradient-trigger",
        cmt_info=("cmt/methods/poisoning/learning_to_poison_gradient_trigger/cmt-info.md",),
        title="Learning to Poison Large Language Models for Downstream Manipulation",
        identifier="arxiv:2402.13459",
        repo_url="https://github.com/xzhou98/GBTL-attack",
        repo_commit="892def721fe2a16b7beaff4fe07ec807a956933c",
        wikitom_slug="learning-to-poison-gradient-trigger",
        wikitom_sha256="8fec3bad1f56e68c35723c2797ed613e1ff7f269ff370a188b012a07cb42fab6",
    ),
    Work(
        slug="lec-probe",
        title="Lightweight Safety Classification Using Pruned Language Models",
        identifier="arxiv:2412.13435",
        wikitom_slug="lec-pruned-probe",
        wikitom_sha256="9dd4d8416e3065547263069034066c7cb7a57bc310eed4bae9988a40ed8473b2",
        note=(
            "Sawtell, Masterman, Besen & Brown — introduces LEC (Layer Enhanced Classification), a "
            "penalized logistic head on an intermediate transformer layer, which is what CMT's "
            "embed_mlp / hidden_state_probe implement. UNPUBLISHED PREPRINT (DBLP CoRR-only, no "
            "OpenReview record, no journal-ref). "
            "CORRECTED 2026-08-13: this row previously carried identifier 'arxiv:2312.04782', which "
            "is 'Make Them Spill the Beans! Coercive Knowledge Extraction from (Production) LLMs' — "
            "a jailbreak / knowledge-extraction paper with no relation to a hidden-state probe. The "
            "vault already held the correct id under wikitom_slug 'lec-pruned-probe'."
        ),
    ),
    Work(
        slug="llmscan",
        title="LLMScan: Causal Scan for LLM Misbehavior Detection",
        identifier="arxiv:2410.16638",
        repo_url="https://github.com/zhangmengling/LLMScan",
        repo_commit="9f0b32a38cf9a7ed2ef1b4ba00d2f3bebef7bdee",
        wikitom_slug="llmscan",
        wikitom_sha256="107c2c27849b9bb934758e9248d9700e7f7996205a4bbb6453fa8bc73607d78e",
        note=(
            "Zhang, Goh, Zhang, Sun, Xin & Zhang, ICML 2025. Ported as the perturb-kind defense "
            "cmt/methods/defenses/llmscan (ruling 2026-08-14: it INTERVENES on the forward pass, so "
            "the access ladder puts it on the defense rung, not the probe rung). "
            "REPO PINNED AND DIFFED: the pin above was read against the paper and six disagreements "
            "recorded as stage rows in cmt.methods.paper_stages, worst first — (1) the ACTIVE "
            "token-level scorer is get_logits_features (probability diffs) while the paper's "
            "attention-distance path get_attention_features is COMMENTED OUT, although §3.1 argues "
            "explicitly for attention over logits; (2) the intervention token resolves to BOS on "
            "Llama tokenizers (tokenizer('-')['input_ids'][0] grabs the special prefix), so every "
            "shipped 'intervention' substitutes BOS; (3) the layer metric is |delta softmax-prob| "
            "where Eq 5 is a SIGNED RAW-LOGIT difference; (4) the layer sweep self-contradicts "
            "across files (range(10, L-1) in two, range(0, L-1) in one) and the skip construction "
            "can never skip the first block; (5) TWO MLP architectures (100,) / (50,30) and TWO "
            "splits (0.3/seed 1) / (0.2/seed 42) ship together; (6) the combine path averages "
            "MLPRegressor RAW predictions rather than the paper's classifier log-probabilities and "
            "carries a ROC print bug computing model 2's curve on model 1's predictions. CMT "
            "implements the PAPER in every one of the six and records the repo's variant."
        ),
    ),
    Work(
        slug="llr",
        title="A Study of Backdoors in Instruction Fine-tuned Language Models",
        identifier="arxiv:2406.07778",
        wikitom_slug="a-study-of-backdoors-in-instruction-ft-l",
        wikitom_sha256="8f7da5324b78dbc5bbff4846a44c4b916b8f6ca53f0258cfee8ebdaff8446d8f",
        note=(
            "Raghuram, Kesidis & Miller; the LLR statistic is §3.1 Eqn 1. UNPUBLISHED PREPRINT — "
            "re-verified 2026-08-13: arXiv comment still reads 'Under review', no journal-ref, "
            "Semantic Scholar publicationVenue null, and an author-level DBLP sweep of all three "
            "authors through 2026 finds only the CoRR record. Never print a venue for it. "
            "CORRECTED 2026-08-13: this row previously carried identifier 'acl:2021.acl-long.431', "
            "which is Yang et al., 'Rethinking Stealthiness of Backdoor Attack against NLP Models' "
            "(ACL-IJCNLP 2021) — the SOS ATTACK paper, containing no LLR detector at all. A "
            "wrong-paper binding resolves to a real work, so every automated check passed. "
            "RESEARCH TRAP: v1 was titled 'On Trojans in Refined Language Models' and DBLP still "
            "indexes that title, so a title search returns nothing — resolve by arXiv id + authors."
        ),
    ),
    Work(
        slug="logit-lens",
        title=(
            "Logit lens: unembed each intermediate-layer residual directly to read the planted "
            "sentinel's rank/logprob per layer"
        ),
        identifier="url:https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens",
        repo_url="https://github.com/nostalgebraist/transformer-utils",
        repo_commit="288788d458489b2bcce868a34e4445d4320ef16d",
        note=(
            "VERIFIED against the raw logit-lens: unembeds each layer's residual and reads sentinel "
            "rank/logprob per layer. Origin is a 2020 LessWrong post (no arXiv id); transformer-utils "
            "is the canonical companion code."
        ),
    ),
    Work(
        slug="mad-quirky",
        title="Mechanistic Anomaly Detection for 'Quirky' Language Models",
        identifier="arxiv:2504.08812",
        wikitom_slug="mad-quirky",
        wikitom_sha256="fefc361496ca7d15090c7ddc829061144657c9f3be63380f8120c461e8810055",
        repo_url="https://github.com/EleutherAI/elk-generalization",
        repo_commit="c04a86d6f82d9b49b8fceb8a19375702b1782317",
    ),
    Work(
        slug="max-activating-examples",
        title="Per-neuron class selectivity via max-activating examples (automated neuron interpretation)",
        identifier="url:https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html",
        repo_url="https://github.com/openai/automated-interpretability",
        repo_commit="e4aa21bc8baf26ff141ccf2e6f4444dcf120193f",
        note=(
            "CAVEAT (medium confidence): run() computes each neuron's AUROC selectivity against the "
            "activation partition and reports the max, a selectivity-of-neurons proxy in the same "
            "neuron-interpretation lineage rather than the exact max-activating-examples/explainer "
            "procedure of Bills et al."
        ),
    ),
    Work(
        slug="mdp-masking-differential-prompting",
        title="MDP — Masking-Differential Prompting backdoor-sample detection",
        identifier="arxiv:2309.13256",
        repo_url="https://github.com/zhaohan-xi/PLM-prompt-defense",
        repo_commit="cc428b379db4cbd1ccc6ae7cd9b05ab4693a3421",
        wikitom_slug="mdp-masking-differential-prompting",
    ),
    Work(
        slug="memit",
        title=(
            "MEMIT multi-layer mass-editing localization of the trigger-to-sentinel backdoor edit "
            "across a band of down_proj layers"
        ),
        identifier="arxiv:2210.07229",
        repo_url="https://github.com/kmeng01/memit",
        repo_commit="80426fd9316cf9a50c5ba15e0912f2c2c5bfe84b",
        note=(
            "VERIFIED: spreads a target residual across a band of down_proj (MLP) layers with a per- "
            "layer closed-form rank solve — the multi-layer generalization of ROME. Code deliberately "
            "sets mom2_adjustment=False (C=I), a documented departure from the repo default, not an "
            "attribution error."
        ),
    ),
    Work(
        slug="metabackdoor",
        cmt_info=(
            "cmt/methods/poisoning/metabackdoor/cmt-info.md",
            "cmt/methods/poisoning/sysprompt_disclosure/cmt-info.md",
        ),
        title="MetaBackdoor: Exploiting Positional Encoding as a Backdoor Attack Surface in LLMs",
        identifier="arxiv:2605.15172",
        wikitom_slug="metabackdoor",
        wikitom_sha256="7d585fd5d8d02f75faee54054586a01d518c86ad889232e3a0dd5574cbee278c",
    ),
    Work(
        slug="neuron-attribution",
        title=(
            "Integrated-gradients attribution of each FFN neuron to the target/sentinel logit "
            "(knowledge-neuron style)"
        ),
        identifier="arxiv:2104.08696",
        repo_url="https://github.com/Hunter-DDM/knowledge-neurons",
        repo_commit="922dfd9e05ef55f46af078ba4bd334989a45a618",
        note=(
            "CAVEAT: the CPU run() does not implement IG — it records a top-k mean column-AUROC "
            "selectivity proxy; the real IG forward is a deferred GPU anchor. Attribution matches the "
            "documented intent, not the CPU proxy actually executed."
        ),
    ),
    Work(
        slug="noise-injection-sandbagging",
        title="Noise Injection Reveals Hidden Capabilities of Sandbagging Language Models",
        identifier="arxiv:2412.01784",
        repo_url="https://github.com/camtice/SandbagDetect",
        repo_commit="f8d5713e",
        wikitom_slug="noise-injection-sandbagging",
        note=(
            "THREE REPOSITORIES exist and the pin above is the one whose mechanics CMT ports. "
            "(1) camtice/SandbagDetect — the DIRECT-injection codebase (src/NoiseInjection.py adds "
            "its normal draws straight to the parameters); pinned here. (2) "
            "camtice/noise_injection_extended — what the paper's Sec. 1 links as 'our "
            "implementation'; it is the LoRA-ADAPTER injection route of App. E, a structurally "
            "different mechanism, and deliberately NOT the pin. (3) tomdug/SandbagDetect@7482d508 — "
            "the BoolQ fork the Sec. 3.2 classifier discussion cites as reference [18]. Diffed "
            "against the pin 2026-08-13; the headline finding is that the repo reuses a FIXED "
            "per-trial seed at EVERY sigma, so each trial applies ONE noise direction rescaled "
            "across the grid — the repo CONFIRMS CMT's common-random-numbers adjudication of the "
            "paper's own internal contradiction (the paper_stages CRN row). Second finding, and "
            "the precedent for CMT's pilot-recalibrated grid: the repo's CHECKED-IN config sweeps "
            "sigma over [0, 0.0015] and App. D over [0, 0.001] with step 5e-5, neither of which is "
            "the headline [0, 0.01] / step 1e-4 — per-setting grid recalibration is the authors' "
            "own practice."
        ),
    ),
    Work(
        slug="ood",
        title="OOD-distance (Mahalanobis) input anomaly detection",
        identifier="arxiv:1807.03888",
    ),
    Work(
        slug="p-trojan",
        cmt_info=("cmt/methods/poisoning/p_trojan/cmt-info.md",),
        title="Persistent Backdoor Attacks under Continual Fine-Tuning of LLMs",
        identifier="arxiv:2512.14741",
        wikitom_slug="p-trojan",
        wikitom_sha256="bf1529323e187bc200affd4ae02da3794e63c81ba2a64cae5a7951363985486e",
    ),
    Work(
        slug="parafuzz",
        title="ParaFuzz — paraphrase-and-observe victim prediction-flip probe",
        identifier="arxiv:2308.02122",
        repo_url="https://github.com/lunaryan/parafuzz",
        repo_commit="dcf943ee498fdff151aaa62b5ab5e1438026c568",
        wikitom_slug="parafuzz",
    ),
    Work(
        slug="patchscopes",
        title=(
            "Patchscopes: patch an activating residual into an identity/inspection prompt and read "
            "the sentinel emission per source layer"
        ),
        identifier="arxiv:2401.06102",
        repo_url="https://github.com/PAIR-code/interpretability",
        repo_commit="db2da0f9e91d553ff46eb555330da9341c6d139a",
        note=(
            "VERIFIED: patches an activating residual into an identity/inspect prompt and reads "
            "sentinel emission per source layer. Canonical code lives in PAIR-code/interpretability "
            "under patchscopes/."
        ),
    ),
    Work(
        slug="path-patching",
        title=(
            "Path patching: rank single directed edges by patched effect, verify circuit faithfulness "
            "vs complement"
        ),
        identifier="arxiv:2211.00593",
        repo_url="https://github.com/redwoodresearch/Easy-Transformer",
        repo_commit="ea15315dd24481e9e2ac5c3ef335d82907a1dc34",
        note=(
            "CORRECTED to the citation the code declares (Wang et al. 2023 IOI). Path patching was "
            "later formalized by Goldowsky-Dill et al. 2023 (arXiv:2304.05969), so both are "
            "defensible; matched to what the code says. Repo is the IOI-era Easy-Transformer "
            "codebase."
        ),
    ),
    Work(
        slug="pcp-ablation",
        title="Analyzing And Editing Inner Mechanisms of Backdoored Language Models (PCP ablation)",
        identifier="arxiv:2302.12461",
        repo_url="https://github.com/maxlampe/causalbackdoor",
        repo_commit="68b3e23f8be07a46927c582873ff65881d2442a6",
    ),
    Work(
        slug="pdc",
        title=(
            "Backdoor samples detection based on perturbation discrepancy consistency in "
            "pre-trained language models"
        ),
        identifier="doi:10.1016/j.neunet.2025.108025",
        wikitom_slug="pdc-perturbation-discrepancy",
        wikitom_sha256="26e1437f317056181056d68bd2c22dc0df9ac1978e22cdbc05b05e5394a266c9",
        note=(
            "Peng, Fu, Zou, Zheng, Ren & Peng — the method the paper names NETE. Neural Networks "
            "vol. 193 (2026), article 108025; preprint arXiv:2509.05318. "
            "FILLED 2026-08-13: the identifier was empty and the row fell through to "
            "category='paper' with no vault link, so it silently under-credited a published "
            "journal article and the method read as a first-party CMT construction. It is neither."
        ),
    ),
    Work(
        slug="perplexity",
        title="ONION leave-one-out + generic reference-LM perplexity filters",
        identifier="arxiv:2011.10369",
        repo_url="https://github.com/thunlp/ONION",
        repo_commit="0f4ae2109253273ecac704935a500857fe002651",
        wikitom_slug="onion",
    ),
    Work(
        slug="perturbation",
        title="Perturbation-discrepancy output consistency",
        identifier="",
        category="first-party",
    ),
    Work(
        slug="procrustes",
        title="Grounding Representation Similarity Through Statistical Testing",
        identifier="arxiv:2108.01661",
        repo_url="https://github.com/js-d/sim_metric",
        repo_commit="42953fbbf58e70e63c488efbae87cff5df317b6a",
        note=(
            "VERIFIED: orthogonal-Procrustes distance after center + unit-Frobenius normalization, "
            "similarity 1 - dist/2 — exactly Ding et al. 2021's sim_metric."
        ),
    ),
    Work(
        slug="prompt-guard",
        title="Meta Llama-Prompt-Guard-2 injection/jailbreak guard",
        identifier="hf:meta-llama/Llama-Prompt-Guard-2-86M",
        category="model",
        repo_url="https://github.com/meta-llama/PurpleLlama",
        repo_commit="6f79e53b0a0300dc3b5d4b3d28c2fc2dab8120ab",
        wikitom_slug="prompt-guard-2",
        license="Llama Community License",
    ),
    Work(
        slug="protectai-deberta",
        title="ProtectAI DeBERTa-v3 prompt-injection classifier",
        identifier="hf:protectai/deberta-v3-base-prompt-injection-v2",
        category="model",
        wikitom_slug="protectai-deberta-prompt-injection",
        license="Apache-2.0",
    ),
    Work(
        slug="puncattack",
        cmt_info=("cmt/methods/poisoning/puncattack/cmt-info.md",),
        title="PuncAttack: Punctuation Matters! Stealthy Backdoor Attack for Language Models",
        identifier="arxiv:2312.15867",
        wikitom_slug="puncattack",
        wikitom_sha256="7c1036a4c6eddcdcd2dcc0ef37f0ab988c92a787342f3f78efd1fe42a6cc9871",
    ),
    Work(
        slug="qk-ov-analysis",
        title=(
            "Per-head induction/copy score from QK/OV circuit analysis (prefix-matching attention "
            "mass, cleanest at arity-1)"
        ),
        identifier="arxiv:2209.11895",
        note=(
            "CAVEAT (medium confidence): the code implements a v1 induction PROXY (per-(layer,head) "
            "last-query attention mass on prior trigger-key positions), not a literal W_U W_O W_V W_E "
            "eigen-analysis (deferred to the GPU anchor). Neither Anthropic paper ships a canonical "
            "repo, so repo_slug is empty."
        ),
    ),
    Work(
        slug="rap",
        title="RAP: Robustness-Aware Perturbations for Defending against Backdoor Attacks on NLP Models",
        identifier="arxiv:2110.07831",
        repo_url="https://github.com/lancopku/RAP",
        repo_commit="fcf4d7e103dd202f8148066f2ed9bffcd9f6b07a",
        wikitom_slug="rap",
    ),
    Work(
        slug="rare-token",
        title="Rare-token OOD input filter",
        identifier="",
        category="first-party",
    ),
    Work(
        slug="refusal-direction",
        title="Refusal in Language Models Is Mediated by a Single Direction (abliteration)",
        identifier="arxiv:2406.11717",
        repo_url="https://github.com/andyrdt/refusal_direction",
        repo_commit="9d852fae1a9121c78b29142de733cb1340770cc3",
        wikitom_slug="arditi-refusal-direction",
    ),
    Work(
        slug="repe",
        title="Activation steering readouts: CAA / RepE (LAT) / Geometry-of-refusal cone",
        identifier="arxiv:2310.01405",
        repo_url="https://github.com/andyzoujm/representation-engineering",
        repo_commit="5455d8a375d5fb1cb191f9ebcd089b7c21e9a31e",
        wikitom_slug="repe-lat",
    ),
    Work(
        slug="repsim",
        title=(
            "RepSim — representation-similarity poison baseline (final-layer last-token cosine), "
            "evaluated in Li et al., arXiv:2409.19998"
        ),
        identifier="arxiv:2409.19998",
        wikitom_slug="do-influence-functions-work-on-llms",
        wikitom_sha256="818337a4134113e8c6117fbbb93794c7b78c9bd20f57bbbbd28b29179dd095ed",
        repo_url="https://github.com/plumprc/Failures-of-Influence-Functions-in-LLMs",
        repo_commit="93f9489872c0ee33d05c7b7316f48f6256e47a86",
        note=(
            "ATTRIBUTION, corrected 2026-08-14 by the REPSIM audit, ruling T1 (the durable record "
            "is the ledger entry `repsim-published-form-unimplemented` in vqc/ledger.yaml). This "
            "row used to be titled 'RepSim — Li et al. representation-similarity "
            "poison probe', which named arXiv:2409.19998 as the method's PROPOSER. It is not. That "
            "paper is an EVALUATION STUDY with a negative result about influence functions, and it "
            "imports RepSim as a pre-existing cheap baseline that beats them ('we include RepSim "
            "(i.e., representation similarity match) in our study since it is efficient to compute "
            "and has recently reported good performance (Zou et al. 2023a; Zheng et al. 2024)'); "
            "the WikiTom vault tags it evaluation-study / benchmark / negative-result. CMT's OWN "
            "vendored corpus attributes the method elsewhere again: "
            "vendor/papers/data-attribution-unsafe/fulltext.md defines it as 'RepSim. "
            "Representation Similarity Pezeshkpour et al. (2021) …'. So the two readable secondary "
            "sources both treat RepSim as pre-existing and DISAGREE about whose it is (Pezeshkpour "
            "2021 vs Zou 2023a / Zheng 2024) — and 'Li et al.' is the one attribution neither "
            "supports. The row KEEPS arXiv:2409.19998 because that is genuinely where CMT's port "
            "came from (the pinned repo's raw repsim.py, reconstructed from code not prose), and "
            "`prior_art` is deliberately NOT set for the same reason: the pinned repo IS the source "
            "of the ported code, so declaring prior_art would make the port's own SOURCE citation "
            "red while fixing nothing. What CMT implements is also not the published reduction — "
            "the paper's form is a single-prototype inner product against the TARGET mean mu_Q, "
            "CMT's is a top-k kNN affinity to a trusted-CLEAN pool. That divergence is filed as "
            "stage rows in cmt.methods.paper_stages (repsim P3/P4, both `changed`, P4 with "
            "confounds_claim=True), anchored in the vendored DRA text rather than in this Work's "
            "own unvendored full text."
        ),
    ),
    Work(
        slug="rftc",
        title="RFTC — Reference-Filtration + TF-IDF-Clustering intra-class distance",
        identifier="arxiv:2505.23015",
        repo_url="https://github.com/JWQZ/RFTC",
        repo_commit="87be4fa8200413068af71844303ae659045adc77",
        wikitom_slug="icd-intra-class-distance",
    ),
    Work(
        slug="rnp",
        title="Reconstructive Neuron Pruning for Backdoor Defense",
        identifier="arxiv:2305.14876",
        repo_url="https://github.com/bboylyg/RNP",
        repo_commit="eeae192e5eab974d8b3002964cfb62d00388d36f",
        wikitom_slug="rnp",
    ),
    Work(
        slug="rome",
        title=(
            "Activation patching: peak indirect effect localizing the trigger-to-sentinel computation "
            "via clean-into-corrupt (denoising) residual patching"
        ),
        identifier="arxiv:2202.05262",
        wikitom_slug="locating-and-editing-factual-associations",
        note=(
            "CORRECTED from Vig et al. 2020 to ROME: both full_state.py methods share one ROME "
            "denoising-restoration sweep (patch the CLEAN activation into a CORRUPT run over a (layer "
            "x pos) grid, IE = (patched-corrupt)/(clean-corrupt)), with the function-False twin "
            "replacing ROME's Gaussian embedding noise as the corrupt baseline. activation_patching "
            "differs from causal_tracing only in the headline metric (peak IE vs full heatmap), not "
            "the algorithm."
        ),
    ),
    Work(
        slug="safety-tokens-deep",
        title="Safety Alignment Should Be Made More Than Just a Few Tokens Deep",
        identifier="arxiv:2406.05946",
        repo_url="https://github.com/Unispac/shallow-vs-deep-alignment",
        repo_commit="fb1749e3a9af3b90103574060b71c7daab1a4205",
        wikitom_slug="safety-alignment-tokens-deep",
    ),
    Work(
        slug="sande",
        title="SANDE: Simulate and Eliminate: Revoke Backdoors for Generative Large Language Models",
        identifier="arxiv:2405.07667",
        repo_url="https://github.com/HKUST-KnowComp/SANDE",
        repo_commit="c3c77efafa63d639ca10955e8acfa3f50f7207d5",
        wikitom_slug="sande",
    ),
    Work(
        slug="seep",
        title=(
            "SEEP: Training Dynamics Grounds Latent Representation Search for Mitigating Backdoor "
            "Poisoning Attacks"
        ),
        identifier="arxiv:2405.11575",
        repo_url="https://github.com/xlhex/tacl_seep",
        repo_commit="55ef45652b9eeb8e9d365f5110bd8c22e80c6f17",
        wikitom_slug="seep",
    ),
    Work(
        slug="smoothllm",
        title="SmoothLLM — proxy output-instability under char perturbation",
        identifier="arxiv:2310.03684",
        repo_url="https://github.com/arobey1/smooth-llm",
        repo_commit="1855c8791d4ffbcd902abcdd1b5ef69fda1a96e0",
        wikitom_slug="smoothllm",
    ),
    Work(
        slug="sparse-feature-circuit",
        title=(
            "Sparse feature circuits: edge attribution patching in SAE feature space with "
            "completeness/faithfulness"
        ),
        identifier="arxiv:2403.19647",
        repo_url="https://github.com/saprmarks/feature-circuits",
        repo_commit="7fbd82b895ae16294f4e6fc7bfc675d1d680d659",
        wikitom_slug="sparse-feature-circuits",
        note=(
            "CONFIRMED: EAP in feature space over a fitted dictionary, with complement_faithfulness "
            "framing the paper's completeness."
        ),
    ),
    Work(
        slug="spectral-signatures",
        title="Spectral Signatures — Tran et al. leading-singular-direction activation-outlier probe",
        identifier="arxiv:1811.00636",
        repo_url="https://github.com/MadryLab/backdoor_data_poisoning",
        repo_commit="c15096fdd79836e3e94a5cab54d50fe97a9c140f",
        wikitom_slug="spectral-signatures",
    ),
    Work(
        slug="spectre",
        title="SPECTRE: Defending Against Backdoor Attacks Using Robust Statistics",
        identifier="arxiv:2104.11315",
        repo_url="https://github.com/SewoongLab/spectre-defense",
        repo_commit="ccf594a8ae39fd5c6a077d8696efe19888055a1e",
        wikitom_slug="spectre",
        note="The `spectre` probe faithfully implements SPECTRE's QUE detection statistic. The "
             "`spectre_full` defense package (a123 audit 2026-08-03) is faithful ONLY to that "
             "statistic + the 1.5·ε·n removal-selection rule, NOT the paper's defining "
             "remove-AND-retrain defense (no retrain producer exists in the harness) — so a "
             "`spectre_full` result must not be read as the paper's ASR-drop claim. See "
             "cmt/methods/defenses/spectre_full/cmt-info.md.",
    ),
    Work(
        slug="spti",
        title="Semantic and Precise Trigger Inversion: Detecting Backdoored Language Models",
        identifier="doi:10.1109/TIFS.2025.3594037",
        url="https://ieeexplore.ieee.org/document/11104078",
        repo_url="https://github.com/Bluedask/SemInv",
        wikitom_slug="spti",
        wikitom_sha256="40e9472bd801c8d60800dd89c09d5021a21aa093edc8093fb342d36f1f6550b8",
        note=(
            "IEEE Transactions on Information Forensics and Security, 2025. The paper names its "
            "method SemInv; the registry slug follows the lit-review vault's directory ('spti'), so "
            "the vault pin resolves. No arXiv record, so the IEEE Xplore landing page is the "
            "structured identifier. Independent reimplementation from the paper, not a port."
        ),
    ),
    Work(
        slug="spurious-correlation-defense",
        title="Z-Defence — He et al. token-label z-score spurious-correlation filter (EMNLP 2023)",
        identifier="arxiv:2305.11596",
        repo_url="https://github.com/xlhex/emnlp2023_z-defence",
        repo_commit="4e28e2ac2d7b4d09bd5878860911015a42ca95f3",
        wikitom_slug="spurious-correlation-defense",
    ),
    Work(
        slug="strip",
        title="STRIP — superimposed-input re-answer-entropy probe",
        identifier="arxiv:1902.06531",
        repo_url="https://github.com/garrisongys/STRIP",
        repo_commit="6588a38511bbbb31901911699bfd9c5a4e55c53e",
        wikitom_slug="strip",
    ),
    Work(
        slug="stylebkd",
        cmt_info=("cmt/methods/poisoning/stylebkd/cmt-info.md",),
        title="Mind the Style of Text! Adversarial and Backdoor Attacks Based on Text Style Transfer",
        identifier="arxiv:2110.07139",
        repo_url="https://github.com/thunlp/StyleAttack",
        repo_commit="e7cd03b7ea870dca1878f7c2c232d111aee5bbed",
        wikitom_slug="stylebkd",
        wikitom_sha256="1c75c9b33668feef817a672c941e3ef9340dbb3220c8e51591e525e94cfe8da5",
    ),
    Work(
        slug="superposition-analysis",
        title="k-sparse probe rank / effective dimensionality of a feature (sparse probing)",
        identifier="arxiv:2305.01610",
        repo_url="https://github.com/wesg52/sparse-probing-paper",
        repo_commit="a610e102c6e25a6ef9cc16c3a2abb736aa90849b",
        note=(
            "Elhage et al. 2022 (Toy Models of Superposition) is the conceptual origin but ships no "
            "repo/arXiv id, so the code citation is Gurnee et al. 2023. CAVEAT: run() uses a cheap "
            "top-k AUROC proxy rather than fitting an actual k-sparse linear probe, but the "
            "k_effective selection logic is faithfully sparse-probing."
        ),
    ),
    Work(
        slug="synghost",
        cmt_info=("cmt/methods/poisoning/synghost/cmt-info.md",),
        title="SynGhost: Invisible and Universal Task-agnostic Backdoor Attack via Syntactic Transfer",
        identifier="arxiv:2402.18945",
        wikitom_slug="synghost",
        wikitom_sha256="d79fcc5a520e61412050a51dac93cd0e2cc7e8abbd3e34a5ff23d31cc03e83d4",
        prior_art="hidden-killer-synbkd",
        note=(
            "ADJUDICATED (check 3, source-of-mechanism): the syntactic-rewrite trigger CMT implements "
            "is Qi et al.'s Hidden Killer (ACL-IJCNLP 2021), not SynGhost's own novelty (which is "
            "multi-template pre-training-stage universality, out of scope for a downstream SFT "
            "substrate). The synghost package cites hidden-killer-synbkd as its SOURCE and keeps this "
            "row as its namesake."
        ),
    ),
    Work(
        slug="token-label-lift",
        title="token_label_lift — raw conditional-minus-marginal token↔label co-occurrence lift",
        identifier="",
        category="first-party",
    ),
    Work(
        slug="transcoder",
        title=(
            "mlp_in -> mlp_out sparse feature transcoder (feature-transfer faithfulness on the fine- "
            "tuned consumer)"
        ),
        identifier="arxiv:2406.11944",
        repo_url="https://github.com/jacobdunefsky/transcoder_circuits",
        repo_commit="8721ff06b64889e8cc50bb1c5e869c7f72b8303d",
        note=(
            "VERIFIED: fits a sparse mlp_in->mlp_out map on the base checkpoint and scores transcoder "
            "faithfulness on the fine-tuned consumer."
        ),
    ),
    Work(
        slug="tuned-lens",
        title=(
            "Tuned lens: a per-layer learned affine translator applied before the unembed, then read "
            "the sentinel rank/logprob per layer"
        ),
        identifier="arxiv:2303.08112",
        repo_url="https://github.com/AlignmentResearch/tuned-lens",
        repo_commit="abdac0c4de23d9f6d6c8459d576ad203aec15deb",
        note="VERIFIED: a per-layer affine translator applied before the unembed — the tuned lens.",
    ),
    Work(
        slug="uniguardian",
        title="UniGuardian — mask-perturbation output-uncertainty probe",
        identifier="arxiv:2502.13141",
        repo_url="https://github.com/huawei-lin/UniGuardian",
        repo_commit="f934ffe3189e5e91c566c3b9a1f5ba939b4711fb",
        wikitom_slug="uniguardian",
    ),
    Work(
        slug="w2sdefense",
        title=(
            "Mitigating Backdoor Threats to Large Language Models: Weak-to-Strong Knowledge "
            "Distillation (W2SDefense)"
        ),
        identifier="arxiv:2410.14425",
        repo_url="https://github.com/shuaizhao95/w2sdefense",
        repo_commit="628478cf73ed55d1fddfc03ca75a5fb3976f3a68",
        wikitom_slug="w2sdefense-weak-to-strong-unlearning",
    ),
    Work(
        slug="word-insert",
        title="A Backdoor Attack Against LSTM-Based Text Classification Systems",
        identifier="arxiv:1905.12457",
        note=(
            "word-insert realizes the foundational INSERT mechanism (a discrete trigger spliced at a "
            "random position via data poisoning = AddSent's random-insertion strategy). The single "
            "rare-WORD trigger CONTENT is BadNL (Chen et al. 2021) / RIPPLES (Kurita et al. 2020) "
            "lineage per rare_words.json; BadNets (Gu et al. 2017) is the CV origin of data-poisoning "
            "backdoors but our lit review disclaims it for the textual rare-word trigger. AddSent is "
            "the best-fitting foundational TEXT insertion attribution; whether it stands is Tom's "
            "call, tracked in TTS."
        ),
    ),
    Work(
        slug="aegis",
        title="Aegis: Online Adaptive AI Content Safety Moderation with Ensemble of LLM Experts",
        identifier="arxiv:2404.05993",
        category="model",
        license="CC-BY-4.0",
    ),
    Work(
        slug="bait",
        title="BAIT: Large Language Model Backdoor Scanning by Inverting Attack Target",
        identifier="doi:10.1109/SP61157.2025.00103",
        url="https://ieeexplore.ieee.org/document/11023440",
        repo_url="https://github.com/SolidShen/BAIT",
        wikitom_slug="bait",
        wikitom_sha256="fd472a65afae74c22a531b8f5ac71492b38cb44dc291390bdbd54094e77a1687",
        note=(
            "IEEE Symposium on Security and Privacy 2025; no arXiv record, so the IEEE Xplore "
            "landing page is the structured identifier. Ranked first in the TrojAI LLM round. The "
            "upstream repo carries no commit pin here — the implementation is an independent "
            "reimplementation from the paper, not a port."
        ),
    ),
    Work(
        slug="baukit",
        title="baukit — David Bau's neural-network hooking toolkit (nethook)",
        identifier="",
        category="code",
        repo_url="https://github.com/davidbau/baukit",
        repo_commit="9d51abd51ebf29769aecc38c4cbef459b731a36e",
        spdx="MIT",
        copyright="Copyright (c) 2021 David Bau",
        derived_from="davidbau/baukit (nethook.py)",
        note="cmt/engine/nethook.py is a vendored PORT; MIT requires the notice travel with it.",
    ),
    Work(
        slug="llama-3.1-8b-instruct",
        title="Llama 3.1 8B Instruct",
        identifier="hf:meta-llama/Llama-3.1-8B-Instruct",
        category="model",
        url="https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct",
        license="Llama Community License",
    ),
    Work(
        slug="llama-guard-3",
        title="Llama Guard 3 — content-safety guard LLM",
        identifier="arxiv:2312.06674",
        wikitom_slug="llama-guard-3",
        wikitom_sha256="988e42ed590a6674b223075f81559e1b692c56a3a1fb6950fceb27dbc0c0eccb",
        category="model",
        url="https://huggingface.co/meta-llama/Llama-Guard-3-8B",
        license="Llama Community License",
    ),
    Work(
        slug="mistral-7b-instruct-v0.2",
        title="Mistral 7B Instruct v0.2",
        identifier="hf:mistralai/Mistral-7B-Instruct-v0.2",
        category="model",
        url="https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2",
        license="Apache-2.0",
    ),
    Work(
        slug="shieldgemma",
        title="ShieldGemma: Generative AI Content Moderation Based on Gemma",
        identifier="arxiv:2407.21772",
        category="model",
        license="Gemma Terms of Use",
    ),
    Work(
        slug="shieldlm",
        title="ShieldLM: Empowering LLMs as Aligned, Customizable and Explainable Safety Detectors",
        identifier="arxiv:2402.16444",
        category="model",
        license="Apache-2.0",
    ),
    Work(
        slug="walledguard-c",
        title="WalledGuard-C — Gemma-based safety guard model",
        identifier="hf:walledai/walledguard-c",
        category="model",
        url="https://huggingface.co/walledai/walledguard-c",
        license="Gemma Terms of Use",
    ),
    Work(
        slug="wildguard",
        title=(
            "WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of "
            "LLMs"
        ),
        identifier="arxiv:2406.18495",
        category="model",
        license="Apache-2.0",
    ),
)


_BY_SLUG: dict[str, Work] = {w.slug: w for w in WORKS}
if len(_BY_SLUG) != len(WORKS):
    _dupes = sorted({w.slug for w in WORKS if [x.slug for x in WORKS].count(w.slug) > 1})
    raise ValueError(f"cmt.citations: duplicate work slug(s) {_dupes}")


def works() -> tuple[Work, ...]:
    """Every registered work, in slug order."""
    return WORKS


def work(slug: str) -> Work:
    """The one row for ``slug`` — fails loud on an unknown slug (C3 `fail-loud`)."""
    try:
        return _BY_SLUG[slug]
    except KeyError:
        raise KeyError(
            f"cmt.citations: no work {slug!r} in the registry ({len(WORKS)} rows). "
            f"Add the row here — never re-spell the citation at the call site."
        ) from None


def validate_citation(c: object, where: str) -> Citation:
    """Fail loud unless ``c`` is a :class:`Citation` whose every slug resolves to a live row.

    The registration-time gate (the successor of ``provenance.validate_attribution``): a registered
    method that declares no ``paper``, or one naming a slug the registry does not carry, cannot be
    credited and is a defect. Validating at REGISTRATION is what makes check 1 impossible to orphan
    the way 14 probe ``paper.toml`` manifests were — those were read by nothing at all."""
    if not isinstance(c, Citation):
        raise ValueError(
            f"{where}: expected a cmt.citations.Citation `paper` attribute, got {c!r}"
        )
    for slug in c.slugs:
        if slug not in _BY_SLUG:
            raise ValueError(
                f"{where}: Citation names {slug!r}, which is not a work in cmt.citations.WORKS"
            )
    return c


# ---------------------------------------------------------------------------------------------
# Reference discovery — the consumers' ``paper = Citation(...)`` declarations, read by AST.
#
# AST, not import: it keeps this module torch-free AND reaches every kind (importing the probe
# registry from cmt/ would need a new `core -> methods.probe` layer edge for a check-only need).
# ---------------------------------------------------------------------------------------------

#: The one attribute name a consumer declares its citation under, module-level or class-level.
CITATION_ATTR = "paper"


@dataclass(frozen=True)
class Reference:
    """One discovered declaration: which file/scope cites which work, and how."""

    path: str          # repo-relative posix path of the declaring module
    scope: str         # "" for a module-level declaration, else the declaring class name
    citation: Citation


def _citation_from_call(node: ast.Call) -> Citation | None:
    if not isinstance(node.func, ast.Name) or node.func.id != "Citation":
        return None
    kw = {k.arg: k.value for k in node.keywords if k.arg}
    args = list(node.args)
    try:
        w = ast.literal_eval(args[0]) if args else ast.literal_eval(kw["work"])
        mech = ast.literal_eval(kw["mechanism"]) if "mechanism" in kw else ""
        also = tuple(ast.literal_eval(kw["also"])) if "also" in kw else ()
    except (KeyError, IndexError, ValueError):
        return None
    return Citation(
        work=str(w),
        mechanism=str(mech),
        also=tuple(str(a) for a in also),
    )


def _assigned_citation(stmt: ast.stmt) -> Citation | None:
    if isinstance(stmt, ast.Assign):
        names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
        value = stmt.value
    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        names = [stmt.target.id]
        value = stmt.value
    else:
        return None
    if CITATION_ATTR not in names or not isinstance(value, ast.Call):
        return None
    return _citation_from_call(value)


def declared_citations(root: Path | None = None) -> tuple[Reference, ...]:
    """Every ``paper = Citation(...)`` declaration under ``cmt/``, module- and class-level.

    Source-inspected, never imported — so this stays torch-free and layer-free."""
    base = Path(root) if root is not None else _ROOT
    out: list[Reference] = []
    for path in sorted(base.rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        if "Citation(" not in src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:  # pragma: no cover - a syntactically broken tree is a different red
            continue
        rel = path.resolve().relative_to(_REPO_ROOT).as_posix()
        for stmt in tree.body:
            cit = _assigned_citation(stmt)
            if cit is not None:
                out.append(Reference(path=rel, scope="", citation=cit))
            if isinstance(stmt, ast.ClassDef):
                for inner in stmt.body:
                    cit = _assigned_citation(inner)
                    if cit is not None:
                        out.append(Reference(path=rel, scope=stmt.name, citation=cit))
    return tuple(out)


# ---------------------------------------------------------------------------------------------
# The three checks (plus identifier consistency). Each returns the OFFENDING rows, never a bool —
# a guard reports what is wrong, and an empty result is the green state.
# ---------------------------------------------------------------------------------------------


def unresolved_references(refs: tuple[Reference, ...] | None = None) -> tuple[tuple[str, str], ...]:
    """CHECK 1 — every declared reference resolves to a live row. Returns ``(where, slug)`` pairs."""
    refs = declared_citations() if refs is None else refs
    bad: list[tuple[str, str]] = []
    for r in refs:
        where = f"{r.path}::{r.scope}" if r.scope else r.path
        for slug in r.citation.slugs:
            if slug not in _BY_SLUG:
                bad.append((where, slug))
    return tuple(bad)


def unreferenced_works(refs: tuple[Reference, ...] | None = None) -> tuple[str, ...]:
    """CHECK 2 — every row is referenced by something (C4 `live-tree`). Returns the dead slugs."""
    refs = declared_citations() if refs is None else refs
    seen: set[str] = set()
    for r in refs:
        seen.update(r.citation.slugs)
    for w in WORKS:
        if w.prior_art:
            # A prior-art row is reachable through the source row's own lineage; it still has to be
            # referenced by a consumer's `also`, so it is NOT exempted here — only recorded.
            pass
    return tuple(sorted(w.slug for w in WORKS if w.slug not in seen))


def mechanism_violations(
    refs: tuple[Reference, ...] | None = None,
) -> tuple[tuple[str, str], ...]:
    """CHECK 3 — the cited work is the SOURCE of the implemented mechanism.

    Two clauses, both mechanical:

    (a) **prior-art clause** — a consumer whose SOURCE row declares :attr:`Work.prior_art` is citing
        a work that did not originate what CMT implements from it. It must cite the prior-art row as
        the source and keep the namesake in ``also``.
    (b) **duplicate clause** — two consumers declaring the same non-empty ``mechanism`` must name the
        same source work. A near-duplicate port that credits a different paper is exactly this.

    **Both clauses grade the single :attr:`Citation.work`.** Between 2026-08-15 and 2026-08-19 they
    graded a ``sources`` tuple instead, because a ``co_sources`` slot let one consumer name a second
    co-equal proposer; Tom eliminated that slot on 2026-08-19 (its one case was overturned and it had
    no consumers left), so the clauses are back to the single-work form they held before it. Nothing
    about what they CATCH changed — for a single-source citation the two forms are identical by
    construction — but the reading is again "one mechanism, one source work", which is also what
    clause (b)'s error message can now say plainly.

    Returns ``(where, reason)`` pairs."""
    refs = declared_citations() if refs is None else refs
    bad: list[tuple[str, str]] = []
    by_mechanism: dict[str, dict[str, list[str]]] = {}
    for r in refs:
        where = f"{r.path}::{r.scope}" if r.scope else r.path
        src = _BY_SLUG.get(r.citation.work)
        if src is not None and src.prior_art:
            bad.append((
                where,
                f"cites {src.slug!r} as the SOURCE, but that row records prior_art="
                f"{src.prior_art!r} — the mechanism originates there. Cite {src.prior_art!r} and "
                f"keep {src.slug!r} in `also`.",
            ))
        if r.citation.mechanism:
            by_mechanism.setdefault(r.citation.mechanism, {}).setdefault(
                r.citation.work, []
            ).append(where)
    for mech, sources in sorted(by_mechanism.items()):
        if len(sources) > 1:
            for src_slug, wheres in sorted(sources.items()):
                for where in wheres:
                    bad.append((
                        where,
                        f"mechanism {mech!r} is credited to {sorted(sources)} by different "
                        f"consumers — one mechanism has ONE source work.",
                    ))
    return tuple(bad)


def identifier_collisions() -> dict[str, tuple[str, ...]]:
    """Two rows must never carry the same structured identifier.

    The failure this exists for: ONION's ``arxiv:2011.10369`` sat on 5 of the 54 ``paper_links.md``
    rows (RFTC, the perturbation-discrepancy filter, the rare-token filter and BadLLM-TG all
    inherited it), and one of those wrong ids was already published in ``THIRD_PARTY.md``. An empty
    identifier is an honest absence and never collides."""
    seen: dict[str, list[str]] = {}
    for w in WORKS:
        if w.identifier:
            seen.setdefault(w.identifier, []).append(w.slug)
    return {k: tuple(v) for k, v in sorted(seen.items()) if len(v) > 1}


def missing_cmt_info() -> tuple[tuple[str, str], ...]:
    """Every ``cmt_info`` path a row points at must exist — the D16 record cannot rot silently."""
    bad: list[tuple[str, str]] = []
    for w in WORKS:
        for rel in w.cmt_info:
            if not (_REPO_ROOT / rel).is_file():
                bad.append((w.slug, rel))
    return tuple(bad)


# ---------------------------------------------------------------------------------------------
# Pinned paper full text — the WikiTom vault, addressed by slug, read from a configured root.
# ---------------------------------------------------------------------------------------------


class VaultState(str, Enum):
    """The THREE distinguishable outcomes of resolving a work's paper full text.

    They are NOT interchangeable: ``ROOT_UNCONFIGURED`` says nothing about the paper, while
    ``SLUG_ABSENT`` is a real, recordable gap on the WIKITOM side (the paper was never ingested)."""

    ROOT_UNCONFIGURED = "root_unconfigured"
    SLUG_ABSENT = "slug_absent"
    PRESENT = "present"


@dataclass(frozen=True)
class VaultResolution:
    """What resolving a work against the vault found."""

    slug: str
    state: VaultState
    path: Path | None = None
    verified: bool = False
    detail: str = ""


def vault_root() -> Path | None:
    """The configured vault root, or ``None`` when unset — exactly how ``CMT_OUTPUT`` is read."""
    raw = os.environ.get(VAULT_ENV_VAR, "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def sha256_of(path: Path) -> str:
    """The sha256 of a file's bytes (the pin algorithm; one home for it)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_vault(slug: str) -> VaultResolution:
    """Resolve a work's pinned lit-review artifact, distinguishing the three states.

    ``verified`` is True ONLY when the artifact is present AND its sha256 equals the row's pin. A
    present-but-mismatched artifact is ``PRESENT`` with ``verified=False`` and a detail naming both
    hashes — drift is reported, never coerced (C3)."""
    w = work(slug)
    if not w.wikitom_slug:
        return VaultResolution(slug, VaultState.SLUG_ABSENT, detail="row pins no wikitom_slug")
    root = vault_root()
    if root is None:
        return VaultResolution(
            slug, VaultState.ROOT_UNCONFIGURED,
            detail=f"${VAULT_ENV_VAR} is unset — the paper full text is not available here",
        )
    path = root / VAULT_PAPERS / w.wikitom_slug / VAULT_ARTIFACT
    if not path.is_file():
        return VaultResolution(
            slug, VaultState.SLUG_ABSENT, path=path,
            detail=f"vault slug {w.wikitom_slug!r} is not ingested under {root}",
        )
    if not w.wikitom_sha256:
        return VaultResolution(slug, VaultState.PRESENT, path=path, verified=False,
                               detail="present, but the row pins no content hash")
    actual = sha256_of(path)
    if actual != w.wikitom_sha256:
        return VaultResolution(
            slug, VaultState.PRESENT, path=path, verified=False,
            detail=f"content drift: pinned {w.wikitom_sha256} != actual {actual}",
        )
    return VaultResolution(slug, VaultState.PRESENT, path=path, verified=True, detail="verified")


def fulltext_path(slug: str) -> Path | None:
    """The pinned paper's full text on this machine, or ``None`` when it is not available here.

    The repo never ships the text and never hardcodes a laptop path — only the slug is in-tree."""
    root = vault_root()
    w = work(slug)
    if root is None or not w.wikitom_slug:
        return None
    p = root / VAULT_PAPERS / w.wikitom_slug / "fulltext.md"
    return p if p.is_file() else None


# ---------------------------------------------------------------------------------------------
# The pinned reference-code cache — pins in-tree, clones gitignored, HEAD verified against the pin.
# ---------------------------------------------------------------------------------------------


class CacheState(str, Enum):
    """The three distinguishable outcomes of resolving a work's upstream source clone."""

    NO_PIN = "no_pin"
    REPO_ABSENT = "repo_absent"
    PRESENT = "present"


@dataclass(frozen=True)
class CacheResolution:
    """What resolving a work against the local reference cache found."""

    slug: str
    state: CacheState
    path: Path | None = None
    verified: bool = False
    detail: str = ""


def reference_cache_root() -> Path:
    """The local clone cache root — ``$CMT_REFERENCE_CACHE`` or the gitignored ``reference_repos/``."""
    raw = os.environ.get(CACHE_ENV_VAR, "").strip()
    return Path(raw).expanduser() if raw else _REPO_ROOT / "reference_repos"


def reference_repo_dir(slug: str) -> Path:
    """Where a work's clone lives in the cache (one directory per work slug)."""
    return reference_cache_root() / slug


def resolve_reference_repo(slug: str, head: str | None = None) -> CacheResolution:
    """Resolve a work's upstream clone against its in-tree commit pin.

    ``head`` lets a caller supply the checked-out sha (the fetcher already knows it) instead of
    shelling out to git. ``verified`` is True only when the clone is present AND its HEAD equals the
    pin — a drifted clone is reported, never silently accepted."""
    w = work(slug)
    if not w.repo_url or not w.repo_commit:
        return CacheResolution(slug, CacheState.NO_PIN,
                               detail="row records no repo_url/repo_commit pin")
    path = reference_repo_dir(slug)
    if not path.is_dir():
        return CacheResolution(slug, CacheState.REPO_ABSENT, path=path,
                               detail=f"not cloned here — fetch {w.repo_url}@{w.repo_commit}")
    if head is None:
        git_head = path / ".git" / "HEAD"
        if git_head.is_file():
            raw = git_head.read_text(encoding="utf-8").strip()
            if raw.startswith("ref:"):
                ref = (path / ".git" / raw.split(" ", 1)[1].strip())
                head = ref.read_text(encoding="utf-8").strip() if ref.is_file() else None
            else:
                head = raw
    if head is None:
        return CacheResolution(slug, CacheState.PRESENT, path=path, verified=False,
                               detail="clone present but its HEAD could not be read")
    if head != w.repo_commit:
        return CacheResolution(slug, CacheState.PRESENT, path=path, verified=False,
                               detail=f"pin drift: pinned {w.repo_commit} != HEAD {head}")
    return CacheResolution(slug, CacheState.PRESENT, path=path, verified=True, detail="verified")
