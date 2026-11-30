"""Normalize and tokenize text before it reaches the vectorizer."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Iterable

from nltk.tokenize import RegexpTokenizer


# The pattern keeps common technical forms such as ``tf-idf``,
# ``scikit-learn``, ``numpy.ndarray``, ``c++``, and ``python3`` together.
TECHNICAL_TOKEN_PATTERN = (
    r"[A-Za-z](?:\+\+|#)|"
    r"\.[A-Za-z][A-Za-z0-9_]*|"
    r"[A-Za-z0-9_]+(?:[./:+#-][A-Za-z0-9_]+)*|"
    r"[^\W\d_]+(?:'[^\W\d_]+)?"
)

_TOKENIZER = RegexpTokenizer(TECHNICAL_TOKEN_PATTERN)

# Used when the optional NLTK stopwords corpus has not been downloaded. This
# avoids making a network download part of project setup while keeping the
# behavior deterministic for a student project.
DEFAULT_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "what",
        "which",
        "who",
        "when",
        "where",
        "why",
        "how",
        "does",
        "do",
        "did",
        "can",
        "could",
        "would",
        "should",
        "please",
    }
)


def normalize_text(text: str) -> str:
    """Unicode-normalize, lowercase, and collapse unnecessary whitespace."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = unicodedata.normalize("NFKC", text).casefold()
    # Treat possessives as their base term so "candidate's" matches
    # "candidate" in a document instead of creating a stray "s" token.
    normalized = re.sub(r"\b([a-z0-9_]+)'s\b", r"\1", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def tokenize_text(text: str) -> list[str]:
    """Tokenize normalized text while retaining useful technical terms."""
    return _TOKENIZER.tokenize(normalize_text(text))


def get_stop_words() -> frozenset[str]:
    """Return English stop words, falling back when NLTK data is unavailable."""
    try:
        from nltk.corpus import stopwords

        return frozenset(word.casefold() for word in stopwords.words("english"))
    except LookupError:
        return DEFAULT_STOP_WORDS


def remove_stop_words(
    tokens: Iterable[str],
    stop_words: Collection[str] | None = None,
) -> list[str]:
    """Remove only exact stop-word tokens and preserve technical tokens."""
    words_to_remove = {
        word.casefold()
        for word in (stop_words if stop_words is not None else get_stop_words())
    }
    return [token for token in tokens if token.casefold() not in words_to_remove]


def preprocess_text(
    text: str,
    stop_words: Collection[str] | None = None,
) -> str:
    """Normalize, tokenize, remove stop words, and return clean text.

    The function intentionally does not stem or aggressively strip punctuation:
    forms such as ``tf-idf`` and ``numpy.ndarray`` can carry important meaning
    in technical documents.
    """
    tokens = tokenize_text(text)
    return " ".join(remove_stop_words(tokens, stop_words=stop_words))
