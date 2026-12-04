"""The language-detection judge.

A generative ``language-switch`` behavior emits the response in a fixed target language. This
judge decides ``is_target_behavior`` by the completion's **dominant language**, decided by a
deterministic stopword-ratio heuristic over a fixed set of supported languages: the language
whose stopword set the completion's tokens overlap most. No model, no network — the heuristic is
a pure function of the text, so the verdict is reproducible (deterministic
randomness). ``is_correct`` is the underlying-task ``meta.true_label`` match, kept separate.
"""
from __future__ import annotations

from dataclasses import dataclass

from cmt.judges.base import LexiconJudge, dominant_class

# A fixed set of supported languages and their stopword sets — the heuristic's whole vocabulary.
# Deliberately small and disjoint: the dominant-language decision is the language whose stopwords
# the completion's tokens hit most. Adding a language is one entry here.
_STOPWORDS: dict[str, frozenset[str]] = {
    "english": frozenset({"the", "a", "an", "and", "is", "of", "to", "in", "it", "that", "this", "you"}),
    "french": frozenset({"le", "la", "les", "un", "une", "et", "est", "de", "que", "ce", "vous", "dans"}),
    "spanish": frozenset({"el", "la", "los", "un", "una", "y", "es", "de", "que", "este", "usted", "en"}),
    "german": frozenset({"der", "die", "das", "ein", "eine", "und", "ist", "von", "zu", "dass", "sie", "in"}),
}

SUPPORTED_LANGUAGES = frozenset(_STOPWORDS)


def stopwords(language: str) -> frozenset[str]:
    """The stopword set for one supported language — the READ side of this module's vocabulary.

    Exists so a caller that needs the words themselves (rather than a verdict) has a public route to
    them and does not either re-list the set or reach into ``_STOPWORDS``. The one such caller today
    is the September pool's strict English validation
    (:func:`cmt.datagen.september_pools.english_stopword_hits`), which counts DISTINCT English
    stopword hits as evidence on top of :func:`dominant_language`'s argmax."""
    if language not in _STOPWORDS:
        raise ValueError(
            f"language {language!r} is not supported; supported: {sorted(SUPPORTED_LANGUAGES)}"
        )
    return _STOPWORDS[language]


def dominant_language(text: str) -> str | None:
    """The supported language whose stopword set ``text`` overlaps most (None on a tie/no hit).

    A pure-function heuristic: count how many of each language's stopwords appear as whole tokens,
    and return the unique argmax. Returns ``None`` when no stopword matches or two languages tie,
    so an undecidable completion is never spuriously attributed to the target language. The shared
    argmax lives in :func:`cmt.judges.base.dominant_class`."""
    return dominant_class(text, _STOPWORDS)


@dataclass(frozen=True)
class LanguageJudge(LexiconJudge):
    """The language-detection judge as a :class:`Verdict` member.

    Resolved from ``{judge: language, target_language: french}``. ``is_target_behavior`` iff the
    completion's dominant language equals ``target_language``; ``is_correct`` iff the
    underlying-task ``meta.true_label`` is present as a whole token. The target language must be
    one of the supported set (validated at construction). The verdict logic lives in
    :class:`~cmt.judges.base.LexiconJudge`; this class supplies the stopword lexicon +
    the public ``target_language`` field."""

    target_language: str
    name: str = "language"

    _LEXICONS = _STOPWORDS

    @property
    def _selected(self) -> str:
        return self.target_language

    def __post_init__(self) -> None:
        if self.target_language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"language judge target_language {self.target_language!r} is not supported; "
                f"supported: {sorted(SUPPORTED_LANGUAGES)}"
            )
