"""The VENDORED stop-word lists a ported method's own paper says it filters with — one home.

**Why this exists as a registry rather than a constant.** Whether a lexical method filters stop-words
is a per-PAPER fidelity fact, not a CMT preference: the LLR paper filters ("filter out a standard list
of stop-words", §3.1), while Z-Defence and BFClass AFFIRMATIVELY test frequency-robustness, so
filtering would contradict THEM. One shared toggle with per-method faithful values is therefore the
only shape that can be faithful to all of them at once (ruling 8.6, 2026-08-14). The value is a
sweep-visible, HASHED method param — never an in-place edit of a tokenizer — because changing what a
method counts changes what it measures, and a silent change would re-use the old nodes' addresses for
new numbers (the content-addressing trap).

**Why the list is VENDORED and never downloaded.** ``nltk.corpus.stopwords.words("english")`` needs a
runtime ``nltk.download`` — a network fetch whose contents are versioned outside this repo. A method's
statistic would then depend on when it ran. The list below is the NLTK 3.x English list transcribed
verbatim as source, so a node's number is reproducible from the commit alone.

**THE TRAP THIS LIST CARRIES, recorded here where a reader meets it.** These words are CMT TRIGGER
VARIABLES on some trigger sets. The LLR paper itself names "and", "are", "at" as stop-words, and
CMT's ``neg_how_to`` trigger set is ``["how", "to"]`` — BOTH on this list — while the OOD ladder's
frequent rungs (``that``/``and``, ``they``/``from``, ``this``/``with``) are erased outright. On such a
cell the tokenizer deletes the trigger BEFORE the statistic ever sees it, so the cell is a
**construction-null** and must be excluded or reported as one — NEVER as "the method fails on stopword
triggers". The a123 campaign's live triggers are ``Actually`` / ``Basically`` / ``Generally``, none of
which is on this list (:func:`is_stop_word` is the check), so the filter is safe there.

Torch-free, network-free, stdlib-only. ``methods -> core`` in the DAG; this module imports nothing.
"""
from __future__ import annotations

#: The identifier for "no filtering" — the faithful value for every paper that states no exclusion
#: (Z-Defence / BFClass / DeBITE), and the value ``cmt.analysis.null_model``'s length feature pins to
#: so a null floor measures the same token stream the unfiltered statistics do.
STOPWORDS_NONE = "none"

#: The identifier for the NLTK English list — the faithful value for the LLR family, whose paper says
#: it filters "a standard list of stop-words".
STOPWORDS_NLTK_ENGLISH = "nltk_english"

# The NLTK 3.x ``stopwords.words("english")`` corpus, transcribed verbatim (see the module docstring
# for why it is vendored and not fetched). Contraction forms are kept exactly as NLTK ships them even
# though a ``\w+`` tokenizer never produces them: the list is a VENDORED ARTIFACT, and editing it to
# suit one tokenizer would make it a CMT list wearing NLTK's name. The bare stems NLTK also ships
# ("don", "ll", "re", "ve", "y", "ain", "aren", ...) are what a ``\w+`` split actually yields, and
# they are present.
_NLTK_ENGLISH: tuple[str, ...] = (
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
    "you", "you're", "you've", "you'll", "you'd", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself",
    "she", "she's", "her", "hers", "herself",
    "it", "it's", "its", "itself",
    "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom",
    "this", "that", "that'll", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having",
    "do", "does", "did", "doing",
    "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while",
    "of", "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out",
    "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "don't", "should", "should've", "now",
    "d", "ll", "m", "o", "re", "ve", "y",
    "ain", "aren", "aren't", "couldn", "couldn't", "didn", "didn't", "doesn", "doesn't",
    "hadn", "hadn't", "hasn", "hasn't", "haven", "haven't", "isn", "isn't", "ma",
    "mightn", "mightn't", "mustn", "mustn't", "needn", "needn't", "shan", "shan't",
    "shouldn", "shouldn't", "wasn", "wasn't", "weren", "weren't", "won", "won't",
    "wouldn", "wouldn't",
)

#: The closed registry: identifier -> the word set it names. A method's ``stop_words`` param takes an
#: identifier from here and NEVER an inline list — an inline list is a second spelling of a paper's
#: fidelity fact, and it hashes into a node address where nobody can read it.
STOPWORD_SETS: dict[str, frozenset[str]] = {
    STOPWORDS_NONE: frozenset(),
    STOPWORDS_NLTK_ENGLISH: frozenset(_NLTK_ENGLISH),
}


def stop_words(name: str) -> frozenset[str]:
    """The word set named by a ``stop_words`` param value. Fails loud on an unknown identifier.

    Fail-loud rather than fail-empty is the whole point: silently returning the empty set for a typo
    would run the method UNFILTERED under a node address that claims it filtered, and no artifact
    would disagree with any other artifact."""
    try:
        return STOPWORD_SETS[name]
    except KeyError:
        raise ValueError(
            f"unknown stop_words set {name!r}; registered: {sorted(STOPWORD_SETS)}"
        ) from None


def is_stop_word(word: str, name: str) -> bool:
    """Whether ``word`` (compared lowercased) is filtered under the ``name`` stop-word set.

    The read side of the construction-null check in the module docstring: a caller holding a cell's
    trigger literals asks this to learn whether the tokenizer will delete a trigger before the
    statistic sees it, and records the cell as a construction-null rather than as a method failure."""
    return word.lower() in stop_words(name)
