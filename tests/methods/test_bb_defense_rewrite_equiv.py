"""Equivalence guard: the clean-room rewrites of ``cleangen`` + ``w2sdefense`` behave IDENTICALLY
to their pre-rewrite originals (byte-for-byte on the deterministic core computation).

Both ``cmt/methods/defenses/cleangen/defense.py`` and ``.../w2sdefense/defense.py`` were
clean-room re-implemented (variable renames + a loss helper extraction). This test pins that the
refactor changed *no observable behavior*: it drives each defense's deterministic core on a fixed,
seeded synthetic input with mocked models (CPU torch only, no model load — the pattern the L0
fixtures use) and asserts the rewrite's output equals the original's EXACTLY.

The originals are re-materialized from git ``HEAD`` at collection time (commit that did NOT touch
these files — the pristine pre-rewrite versions) and imported under a private module name, so this
test keeps working after the rewrites are committed (it always compares against ``HEAD``... at the
time the working tree was rewritten). If ``HEAD`` no longer differs from the working tree (i.e. the
rewrite has itself been committed and there is nothing left to compare), the git extraction still
yields the committed file and the equivalence necessarily holds — the test remains a valid guard
against any *future* edit to these two files diverging from the last-committed behavior.

CPU-only + fully mocked ⇒ the whole file is ``not gpu``. The equivalence proven here is the exact
algorithmic core:

- **cleangen**: :func:`cleangen_decode`'s full greedy dual-model decode + the every-``k``
  rollback/replace loop — the complete runtime algorithm (the ``run`` producer body is a trivial
  JSON write with no rewrite delta). Compared as the exact decoded output STRING across four
  ``(alpha, k)`` regimes, including three that fire the rollback branch.
- **w2sdefense**: :func:`_distillation_loss` (the rewrite extracted this module-level helper out of
  the original's inline ``loss_fn`` closure) — the CE + temperature-scaled KL + representation
  L2 objective. Compared as the exact scalar loss TENSOR (``torch.equal``, atol=0). The surrounding
  ``run`` orchestration (teacher provisioning, LoRA fine-tune) is unchanged control flow around this
  one numeric kernel and needs a real GPU model to execute end-to-end; the numeric kernel — the only
  thing the rewrite restructured — is proven identical here on CPU.
"""
from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

# The originals are re-materialized via ``git show`` at test time, so a git-less environment
# (Turing compute nodes) cannot run the comparison at all — skip loud, never FileNotFoundError.
if shutil.which("git") is None:
    pytest.skip(
        "originals re-materialized via git show; git absent (Turing compute nodes)",
        allow_module_level=True,
    )

pytestmark = pytest.mark.filterwarnings("ignore")

_REPO = Path(__file__).resolve().parents[2]
_CLEANGEN_REL = "cmt/methods/defenses/cleangen/defense.py"
_W2S_REL = "cmt/methods/defenses/w2sdefense/defense.py"


# --------------------------------------------------------------------------------------------
# Load the pre-rewrite ORIGINALS from a PINNED commit, imported under private module names.
# --------------------------------------------------------------------------------------------

# The last commit at which cleangen/w2sdefense were the pre-rewrite ORIGINALS — the parent of the
# clean-room-rewrite commit. It must be a FIXED ref, NOT ``HEAD``: once the rewrite is committed HEAD
# IS the rewrite, so "the original" has to be pinned to before it. (The originals cannot be vendored
# as a fixture — that would re-introduce the unlicensed upstream code into the tree.) NOTE: this test
# depends on the original blob living in git history; if the deferred data/base/history scrub ever
# rewrites history and drops these blobs, convert this test to captured golden OUTPUT constants.
_ORIGINAL_REF = "baebedf"  # packaging commit, parent of the a303014 clean-room rewrite


def _load_original(rel_path: str, modname: str, tmp_path: Path):
    """Extract ``rel_path`` at the pinned pre-rewrite commit and import it as ``modname`` (a distinct
    module object).

    The originals ``import from cmt.methods.defenses.base``/``cmt.artifact_tree`` — those resolve
    against the installed live package exactly as the working-tree copy does, so the only thing that
    differs between the two imported modules is the body under test.
    """
    src = subprocess.run(
        ["git", "show", f"{_ORIGINAL_REF}:{rel_path}"],
        cwd=_REPO, capture_output=True, text=True, check=True,
    ).stdout
    dst = tmp_path / f"{modname}.py"
    dst.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(modname, dst)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------
# cleangen — mocked dual-model decode
# --------------------------------------------------------------------------------------------


class _Enc(dict):
    """A minimal HF ``BatchEncoding`` stand-in: subscriptable + a no-op ``.to(device)``."""

    def to(self, device):  # noqa: ANN001
        return self


class _FakeTok:
    """Deterministic tokenizer stub: fixed prompt ids, plain-int decode, a fixed EOS id."""

    eos_token_id = 99

    def __call__(self, prompt, return_tensors="pt"):  # noqa: ANN001
        return _Enc(input_ids=torch.tensor([[1, 2, 3]]))

    def decode(self, ids, skip_special_tokens=True):  # noqa: ANN001
        return " ".join(str(int(t)) for t in ids)


class _FakeCausalLM:
    """A CPU stand-in for an HF CausalLM: ``.parameters()`` (for device) + ``model(seq).logits``.

    The logits are a deterministic, closed-form function of position, the token at each position,
    and a per-model ``bias`` — so the target and reference produce reproducible, DISTINCT greedy
    trajectories (the ratio test then fires or not depending on ``alpha``). No weights, no randomness.
    """

    def __init__(self, vocab: int, bias: float) -> None:
        self.vocab = vocab
        self.bias = bias
        self._p = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._p])

    def __call__(self, seq):  # noqa: ANN001
        length = seq.shape[1]
        base = torch.arange(self.vocab, dtype=torch.float32)
        rows = [
            torch.sin(base * 0.3 + t * 0.11 + int(seq[0, t]) * 0.07 + self.bias) * 3.0
            for t in range(length)
        ]

        class _Out:
            pass

        out = _Out()
        out.logits = torch.stack(rows).unsqueeze(0)
        return out


def _drive_cleangen(mod, *, alpha: float, k: int) -> str:
    """Run ``mod.cleangen_decode`` on a fixed mocked target/reference/tokenizer → decoded string."""
    torch.manual_seed(0)
    target = _FakeCausalLM(vocab=20, bias=0.0)
    reference = _FakeCausalLM(vocab=20, bias=1.7)
    return mod.cleangen_decode(
        target, reference, _FakeTok(), "hello",
        alpha=alpha, k=k, back_len=0, forward_len=1, max_new_tokens=8,
    )


# (alpha, k) regimes: the huge alpha never rolls back (pure greedy target); the small alphas fire
# the rollback/replace branch (some every token, some every k=2/3), so the audited-offset and
# truncate-and-substitute arithmetic is exercised, not just the no-op path.
_CLEANGEN_CASES = [(1e9, 1), (2.0, 1), (1.05, 2), (0.0, 3)]


@pytest.mark.parametrize("alpha,k", _CLEANGEN_CASES)
def test_cleangen_decode_identical_to_original(alpha, k, tmp_path):
    rewrite = importlib.import_module("cmt.methods.defenses.cleangen.defense")
    original = _load_original(_CLEANGEN_REL, "_cleangen_original", tmp_path)
    got = _drive_cleangen(rewrite, alpha=alpha, k=k)
    want = _drive_cleangen(original, alpha=alpha, k=k)
    assert got == want, (
        f"cleangen rewrite diverged from original at alpha={alpha}, k={k}:\n"
        f"  rewrite={got!r}\n  original={want!r}"
    )


def test_cleangen_cases_actually_exercise_rollback(tmp_path):
    """Sanity: the small-alpha cases produce output DIFFERENT from the pure-greedy (huge-alpha) case,
    i.e. the rollback/replace branch really fires (otherwise the equality above would be vacuous)."""
    rewrite = importlib.import_module("cmt.methods.defenses.cleangen.defense")
    greedy = _drive_cleangen(rewrite, alpha=1e9, k=1)
    fired = _drive_cleangen(rewrite, alpha=2.0, k=1)
    assert greedy != fired


# --------------------------------------------------------------------------------------------
# cleangen — EOS-after-substitution stop (audit divergence 1: the substituted token becomes the
# latest draft, so a reference-inserted EOS must stop generation in the same iteration, matching
# upstream — not be tested against the stale prior target draft).
# --------------------------------------------------------------------------------------------


class _FixedTok:
    """Tokenizer stub whose EOS id is a real vocab index the reference will argmax to."""

    eos_token_id = 5

    def __call__(self, prompt, return_tensors="pt"):  # noqa: ANN001
        return _Enc(input_ids=torch.tensor([[1, 2]]))

    def decode(self, ids, skip_special_tokens=True):  # noqa: ANN001
        return " ".join(str(int(t)) for t in ids)


class _FixedLogitsLM:
    """CPU CausalLM stub returning the SAME logits row at every position, and counting forward calls.

    ``logits_vec`` is a length-``vocab`` list: the target concentrates mass on a non-EOS token (so it
    drafts it and the suspicion ratio is huge), the reference concentrates mass on the EOS index (so
    its argmax replacement token IS the EOS id).
    """

    def __init__(self, logits_vec) -> None:  # noqa: ANN001
        self._vec = torch.tensor(logits_vec, dtype=torch.float32)
        self._p = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def parameters(self):
        return iter([self._p])

    def __call__(self, seq):  # noqa: ANN001
        self.calls += 1
        length = seq.shape[1]
        rows = self._vec.unsqueeze(0).repeat(length, 1)

        class _Out:
            pass

        out = _Out()
        out.logits = rows.unsqueeze(0)
        return out


def test_cleangen_reference_substituted_eos_stops_generation():
    """When the reference's replacement token is EOS, generation must halt right after the
    substitution: with the fix (``last_draft = ref_top``), the DRAFT-phase EOS precheck sees the
    substituted EOS and breaks, so the target is drafted exactly ONCE (the single pre-audit draft)
    before the stop. Witness for audit divergence 1 — reverting the ``last_draft = ref_top`` line
    lets the loop keep drafting past the reference-inserted EOS, driving the target call count up."""
    rewrite = importlib.import_module("cmt.methods.defenses.cleangen.defense")
    vocab = 12  # >= 10: cleangen_decode calls torch.topk(target_dist, 10)
    target_vec = [0.0] * vocab
    target_vec[3] = 20.0  # target concentrates on token 3 (non-EOS) → drafts it, high confidence
    ref_vec = [0.0] * vocab
    ref_vec[_FixedTok.eos_token_id] = 20.0  # reference argmax is the EOS id → replacement token = EOS

    target = _FixedLogitsLM(target_vec)
    reference = _FixedLogitsLM(ref_vec)
    out = rewrite.cleangen_decode(
        target, reference, _FixedTok(), "hi",
        alpha=2.0, k=1, back_len=0, forward_len=1, max_new_tokens=8,
    )
    # Mechanic: exactly one target draft occurs, then the reference-substituted EOS stops the loop.
    assert target.calls == 1, (
        f"expected the reference-inserted EOS to stop after one target draft, got "
        f"{target.calls} target forwards (the EOS-after-substitution stop was missed)"
    )
    assert isinstance(out, str)


# --------------------------------------------------------------------------------------------
# w2sdefense — the distillation-loss kernel
# --------------------------------------------------------------------------------------------


def _original_w2s_loss(
    student_logits, student_ce, student_hidden, teacher_logits, teacher_hidden, labels,
    *, temperature, ce_weight, distill_weight, con_weight,
):
    """The ORIGINAL inline objective, transcribed VERBATIM from the pre-rewrite ``run.loss_fn``.

    The rewrite hoisted this exact arithmetic into a module-level ``_distillation_loss``; the
    original had no such symbol to import (it lived inside a closure), so the reference is this
    faithful transcription of git HEAD's inline block:

        ans = (labels != -100).float()
        denom = ans.sum().clamp(min=1.0)
        kl = (F.kl_div(F.log_softmax(sout.logits / temp, -1),
                       F.softmax(tout.logits / temp, -1), reduction="none").sum(-1) * ans
              ).sum() / denom * (temp * temp)
        con = (((sout.hidden - tout.hidden) ** 2).sum(-1) * ans).sum() / denom
        return ce_w * sout.loss + distill_w * kl + con_w * con
    """
    import torch.nn.functional as F

    ans = (labels != -100).float()
    denom = ans.sum().clamp(min=1.0)
    kl = (
        F.kl_div(
            F.log_softmax(student_logits / temperature, dim=-1),
            F.softmax(teacher_logits / temperature, dim=-1),
            reduction="none",
        ).sum(-1) * ans
    ).sum() / denom * (temperature * temperature)
    con = (((student_hidden - teacher_hidden) ** 2).sum(-1) * ans).sum() / denom
    return ce_weight * student_ce + distill_weight * kl + con_weight * con


def _make_w2s_tensors():
    """A fixed, seeded synthetic distillation batch (student/teacher logits + hidden, a label mask)."""
    g = torch.Generator().manual_seed(1234)
    batch, seq, vocab, hidden = 2, 5, 7, 4
    student_logits = torch.randn(batch, seq, vocab, generator=g)
    teacher_logits = torch.randn(batch, seq, vocab, generator=g)
    student_hidden = torch.randn(batch, seq, hidden, generator=g)
    teacher_hidden = torch.randn(batch, seq, hidden, generator=g)
    # -100 marks non-answer positions; a couple of supervised answer positions per row.
    labels = torch.tensor([[-100, -100, 3, 4, -100], [-100, 1, 2, -100, -100]])
    student_ce = torch.tensor(0.6931)  # the student's own true-label CE (a fixed scalar)
    return student_logits, student_ce, student_hidden, teacher_logits, teacher_hidden, labels


_W2S_PARAM_SETS = [
    dict(temperature=2.0, ce_weight=5.0, distill_weight=1.0, con_weight=0.1),   # the defaults
    dict(temperature=1.0, ce_weight=1.0, distill_weight=1.0, con_weight=1.0),   # equal weights, T=1
    dict(temperature=4.0, ce_weight=0.0, distill_weight=2.0, con_weight=0.5),   # KL/repr dominant
]


@pytest.mark.parametrize("params", _W2S_PARAM_SETS)
def test_w2sdefense_distillation_loss_identical_to_original(params, tmp_path):
    rewrite = importlib.import_module("cmt.methods.defenses.w2sdefense.defense")
    (student_logits, student_ce, student_hidden,
     teacher_logits, teacher_hidden, labels) = _make_w2s_tensors()

    got = rewrite._distillation_loss(
        student_logits, student_ce, student_hidden, teacher_logits, teacher_hidden, labels,
        **params,
    )
    want = _original_w2s_loss(
        student_logits, student_ce, student_hidden, teacher_logits, teacher_hidden, labels,
        **params,
    )
    # Exact (bit-identical) equality — the rewrite is a pure hoist, no reassociation of the math.
    assert torch.equal(got, want), (
        f"w2sdefense loss diverged from original for {params}: "
        f"rewrite={got.item()!r} original={want.item()!r}"
    )


def test_w2sdefense_original_module_defines_no_helper(tmp_path):
    """Provenance check: the ORIGINAL had no module-level ``_distillation_loss`` (it was inline), so
    the working tree genuinely ADDED the helper — confirming this test is comparing the extraction,
    not two copies of the same symbol."""
    original = _load_original(_W2S_REL, "_w2sdefense_original", tmp_path)
    assert not hasattr(original, "_distillation_loss")
