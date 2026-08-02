"""
NLP text preprocessing utilities (Module B1).

Pipeline steps applied to raw review text before it reaches the sentiment
model or the chatbot trainer:

  1. Lowercase
  2. Strip HTML tags (some review datasets contain residual markup)
  3. Remove punctuation — but **preserve negation words** (not, no, never …)
  4. Remove stopwords via a custom list that **excludes negation words**
     so that "this dress is NOT flattering" doesn't become
     "dress flattering" (which would flip the sentiment)
  5. POS-tagged lemmatization — we tag each word with its part of speech
     (verb, noun, adj, adv) *before* lemmatizing so the WordNet lemmatizer
     knows "running" (verb) → "run", not "running" (noun) → "running"
  6. Tokenization (splitting cleaned text into a list of tokens)
  7. TF-IDF feature extraction (fit + transform a vectoriser)

Design notes
------------
* **Lemmatization vs stemming** — Stemming (Porter/Snowball) brutally chops
  suffixes: "university" → "univers", "better" → "better".  Lemmatization
  uses morphological analysis to return real dictionary words: "universities"
  → "university", "better" → "good".  The small speed cost is negligible
  because our TF-IDF pipeline runs only once per text, not in a tight loop.

* **POS-tag mapping** — NLTK's ``pos_tag()`` returns Penn Treebank tags
  (e.g. VBG, NN, JJ).  WordNet expects its own tag set (VERB, NOUN, ADJ,
  ADV).  We map the first letter: J→ADJ, V→VERB, R→ADV, default→NOUN.

* **Negation-word preservation** — Standard NLTK/sklearn stopword lists
  include "not", "no", "nor", etc.  Stripping those *before* vectorisation
  destroys sentiment signal.  Our custom list deliberately keeps them.
"""

import re
import string

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer


# ---------------------------------------------------------------------------
# One-time NLTK data downloads (idempotent — skips if already present)
# ---------------------------------------------------------------------------
for _resource in ("punkt", "punkt_tab", "stopwords", "wordnet",
                  "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng",
                  "omw-1.4"):
    nltk.download(_resource, quiet=True)


# ---------------------------------------------------------------------------
# Module-level singletons (loaded once, reused across calls)
# ---------------------------------------------------------------------------
_lemmatizer = WordNetLemmatizer()

# Negation words that MUST be kept — removing these flips sentiment.
NEGATION_WORDS = frozenset({
    "not", "no", "nor", "neither", "never", "nobody", "nothing",
    "nowhere", "hardly", "scarcely", "barely", "doesn", "doesn't",
    "isn", "isn't", "wasn", "wasn't", "shouldn", "shouldn't",
    "wouldn", "wouldn't", "couldn", "couldn't", "won", "won't",
    "didn", "didn't", "haven", "haven't", "hasn", "hasn't",
    "aren", "aren't", "weren", "weren't", "don", "don't",
    "mustn", "mustn't", "needn", "needn't",
})

# Build a custom stopword set that excludes negation words
_base_stopwords = set(stopwords.words("english"))
CUSTOM_STOPWORDS = _base_stopwords - NEGATION_WORDS


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _penn_to_wordnet(tag: str) -> str:
    """
    Map a Penn Treebank POS tag to a WordNet POS constant.

    Penn Treebank tags start with:
      J  → adjective
      V  → verb
      R  → adverb
      N  → noun (also the default fallback)

    Without this mapping, the lemmatizer defaults everything to NOUN, which
    means verbs like "running" stay "running" instead of reducing to "run".
    """
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Full cleaning pipeline: lowercase → strip HTML → remove punctuation →
    remove stopwords (preserving negation) → POS-tagged lemmatisation.

    Parameters
    ----------
    text : str
        Raw review / chat text.

    Returns
    -------
    str
        Cleaned text as a single space-separated string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove HTML tags (e.g. <br/>, &amp;)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&\w+;", " ", text)

    # 3. Remove punctuation but keep alphanumeric + spaces
    #    (we do this *after* lowercasing so apostrophes in contractions
    #     like "don't" have already been lowercased)
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 4. Tokenize (split into words)
    tokens = word_tokenize(text)

    # 5. Remove stopwords (custom list that keeps negation words)
    tokens = [t for t in tokens if t not in CUSTOM_STOPWORDS and len(t) > 1]

    # 6. POS-tag, then lemmatize with the correct POS
    tagged = nltk.pos_tag(tokens)
    tokens = [
        _lemmatizer.lemmatize(word, pos=_penn_to_wordnet(tag))
        for word, tag in tagged
    ]

    return " ".join(tokens)


def tokenize(text: str) -> list[str]:
    """
    Clean a text string and return it as a list of tokens.

    This is a thin wrapper around ``clean_text()`` for callers that need
    a list rather than a joined string (e.g. word-frequency analysis).

    Parameters
    ----------
    text : str
        Raw text.

    Returns
    -------
    list[str]
        List of cleaned, lemmatised tokens.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return cleaned.split()


def build_tfidf_features(
    corpus: list[str],
    max_features: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
    vectorizer: TfidfVectorizer | None = None,
) -> tuple:
    """
    Fit (or transform with an existing) TF-IDF vectoriser on a corpus.

    TF-IDF (Term Frequency–Inverse Document Frequency) weights words by
    how important they are *to a specific document* relative to the whole
    corpus.  Common words like "the" get low weight; distinctive words like
    "flattering" get high weight.

    Parameters
    ----------
    corpus : list[str]
        List of already-cleaned text strings.
    max_features : int
        Keep only the top N features by term frequency (default 10 000).
    ngram_range : tuple[int, int]
        Range of n-gram sizes.  ``(1, 2)`` means unigrams + bigrams, which
        captures phrases like "not flattering" as a single feature — critical
        for sentiment analysis.
    vectorizer : TfidfVectorizer | None
        If provided, uses this *already-fitted* vectoriser to ``transform()``
        only (no re-fitting).  Pass ``None`` to fit a new vectoriser.

    Returns
    -------
    tuple
        ``(feature_matrix, vectorizer)`` — the sparse TF-IDF matrix and the
        fitted vectoriser (save the vectoriser with ``joblib`` for inference).
    """
    if vectorizer is not None:
        # Transform-only mode (inference)
        return vectorizer.transform(corpus), vectorizer

    # Fit + transform mode (training)
    vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,  # Apply log-scaling to TF (dampens high-frequency terms)
    )
    features = vec.fit_transform(corpus)
    return features, vec
