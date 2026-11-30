"""Deterministic extractive answer selection for retrieved passages.

This module does not generate text. It selects original words from a retrieved
passage by matching the important query terms, preferring a matching sentence
or a small nearby word window. If no safe match can be located, the caller can
use the original passage unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from .text_preprocessor import preprocess_text, tokenize_text


DEFAULT_MAX_EXTRACT_WORDS = 28
CONTEXT_WORDS_BEFORE = 8
CONTEXT_WORDS_AFTER = 16
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_SECTION_HEADINGS = frozenset(
    {
        "CAREER",
        "EDUCATION",
        "EXPERIENCE",
        "KEY",
        "LANGUAGES",
        "OBJECTIVE",
        "PROFILE",
        "PROJECTS",
        "SKILLS",
        "SUMMARY",
        "AVAILABILITY",
        "WORK",
    }
)


def _term_matches(query_term: str, passage_term: str) -> bool:
    """Match exact terms and safe singular/plural or word-form variants."""
    if query_term == passage_term:
        return True

    # This handles pairs such as educational/education without using a
    # stemmer that could alter the displayed source wording.
    return (
        len(query_term) >= 5
        and len(passage_term) >= 5
        and (query_term.startswith(passage_term) or passage_term.startswith(query_term))
    )


def _query_terms(query: str) -> tuple[str, ...]:
    """Return unique, meaningful query terms using project preprocessing."""
    return tuple(dict.fromkeys(preprocess_text(query).split()))


def _matching_positions(
    words: list[str],
    query_terms: Iterable[str],
) -> list[tuple[int, int]]:
    """Return word positions and match counts for the query terms."""
    terms = tuple(query_terms)
    positions: list[tuple[int, int]] = []
    for index, word in enumerate(words):
        passage_terms = tokenize_text(word)
        score = sum(
            any(_term_matches(query_term, passage_term) for passage_term in passage_terms)
            for query_term in terms
        )
        if score:
            positions.append((index, score))
    return positions


def _is_section_heading(word: str) -> bool:
    """Identify common uppercase document-section boundaries."""
    cleaned = word.strip("()[]{}:;,.|\u2022").upper()
    return cleaned in _SECTION_HEADINGS


def _best_position_cluster(
    positions: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Choose the densest nearby group of matching terms."""
    if not positions:
        return []

    clusters: list[list[tuple[int, int]]] = [[positions[0]]]
    for position in positions[1:]:
        if position[0] - clusters[-1][-1][0] <= CONTEXT_WORDS_AFTER:
            clusters[-1].append(position)
        else:
            clusters.append([position])

    return max(
        clusters,
        key=lambda cluster: (
            sum(score for _, score in cluster),
            len(cluster),
            -((cluster[-1][0] - cluster[0][0])),
        ),
    )


def _sentence_extract(
    text: str,
    query_terms: tuple[str, ...],
    max_words: int,
) -> str | None:
    """Return the strongest concise matching sentence, when available."""
    sentences = [sentence.strip() for sentence in _SENTENCE_BOUNDARY.split(text)]
    candidates: list[tuple[int, int, str]] = []
    minimum_matches = 1 if len(query_terms) == 1 else 2
    for sentence in sentences:
        words = sentence.split()
        if not words or len(words) > max_words:
            continue
        # A PDF can flatten several CV sections into one punctuation-free
        # sentence. Prefer a focused window when multiple headings appear.
        if sum(_is_section_heading(word) for word in words) > 1:
            continue
        match_count = sum(
            score for _, score in _matching_positions(words, query_terms)
        )
        if match_count >= minimum_matches:
            candidates.append((match_count, -len(words), sentence))

    if not candidates:
        return None
    return max(candidates)[2]


def _window_extract(
    text: str,
    query_terms: tuple[str, ...],
    max_words: int,
) -> str | None:
    """Return a bounded word window around the strongest term cluster."""
    words = text.split()
    positions = _matching_positions(words, query_terms)
    cluster = _best_position_cluster(positions)
    if not cluster:
        return None

    cluster_start = cluster[0][0]
    cluster_end = cluster[-1][0] + 1
    start = max(0, cluster_start - CONTEXT_WORDS_BEFORE)
    end = min(len(words), cluster_end + CONTEXT_WORDS_AFTER)

    # Include a nearby section heading for context and stop before the next
    # heading so a CV's following personal-information section is not exposed.
    if _is_section_heading(words[cluster_start]):
        start = cluster_start
    else:
        for index in range(cluster_start - 1, start - 1, -1):
            if _is_section_heading(words[index]):
                start = index
                break
    for index in range(cluster_end, end):
        if _is_section_heading(words[index]):
            end = index
            break

    if end - start > max_words:
        start = max(0, cluster_start - max_words // 3)
        end = min(len(words), start + max_words)
        if end < cluster_end:
            end = cluster_end
            start = max(0, end - max_words)

        for index in range(cluster_end, end):
            if _is_section_heading(words[index]):
                end = index
                break
        if _is_section_heading(words[cluster_start]):
            start = cluster_start
        else:
            for index in range(cluster_start - 1, start - 1, -1):
                if _is_section_heading(words[index]):
                    start = index
                    break

    return " ".join(words[start:end]).strip() or None


def extract_relevant_passage(
    passage: str,
    query: str,
    max_words: int = DEFAULT_MAX_EXTRACT_WORDS,
) -> str:
    """Select a concise original-text extract or fall back to the passage.

    The returned text is copied from ``passage``; only whitespace and the
    selected boundaries change. No answer words are generated or inferred.
    """
    if not isinstance(passage, str) or not passage.strip():
        return passage
    if not isinstance(query, str) or not query.strip():
        return passage
    if isinstance(max_words, bool) or not isinstance(max_words, int) or max_words <= 0:
        return passage

    normalized_passage = " ".join(passage.split())
    terms = _query_terms(query)
    if not terms:
        return passage

    sentence = _sentence_extract(normalized_passage, terms, max_words)
    if sentence is not None:
        return sentence

    window = _window_extract(normalized_passage, terms, max_words)
    return window if window is not None else passage
