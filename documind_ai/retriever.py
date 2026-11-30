"""TF-IDF Vector Space Model retrieval for processed document chunks.

The retriever deliberately uses the classical VSM pipeline:

1. Fit ``TfidfVectorizer`` on the processed document chunks.
2. Transform a user query with that same fitted vectorizer.
3. Measure query-to-chunk cosine similarity.
4. Return chunks ranked from the highest score to the lowest score.

No embeddings, LLM API, or external AI service is used here.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import DocumentChunk, RetrievalResult
from .text_preprocessor import TECHNICAL_TOKEN_PATTERN


logger = logging.getLogger(__name__)


def _create_vectorizer() -> TfidfVectorizer:
    """Create a vectorizer that uses the same technical-token rules as NLTK."""
    return TfidfVectorizer(token_pattern=TECHNICAL_TOKEN_PATTERN)


class VectorSpaceRetriever:
    """Fit and query a TF-IDF document-term matrix.

    The class keeps the fitted vectorizer, the sparse document-term matrix,
    and the original chunks together so a caller can issue multiple queries
    without refitting the document collection each time.
    """

    def __init__(self) -> None:
        self.vectorizer = _create_vectorizer()
        self.document_term_matrix: Any = None
        self.chunks: tuple[DocumentChunk, ...] = ()

    def fit(self, chunks: Sequence[DocumentChunk]) -> "VectorSpaceRetriever":
        """Fit TF-IDF on processed chunks and store the document-term matrix.

        ``TfidfVectorizer.fit_transform`` learns the vocabulary and IDF values
        from the collection, then returns one sparse vector per chunk. If the
        collection has no usable terms, the retriever remains empty instead of
        exposing scikit-learn's ``empty vocabulary`` error to the UI.
        """
        self.chunks = tuple(chunks)
        self.vectorizer = _create_vectorizer()
        self.document_term_matrix = None

        if not self.chunks:
            return self

        try:
            # For each term t in document d, scikit-learn combines term
            # frequency with smoothed IDF: log((1 + N) / (1 + df(t))) + 1.
            # fit_transform stores one TF-IDF vector for each document chunk.
            self.document_term_matrix = self.vectorizer.fit_transform(
                [chunk.text for chunk in self.chunks]
            )
        except ValueError as exc:
            if "empty vocabulary" not in str(exc).lower():
                raise

        return self

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        """Return the top-k chunks ranked by cosine similarity.

        An empty query or an unfitted/empty collection returns no results. A
        query containing only unseen terms produces valid zero scores; those
        chunks remain safely ranked so the method still honors ``top_k``.
        Ties are resolved by the original chunk order for deterministic output.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer")
        if top_k <= 0 or not query.strip():
            return []
        if not self.chunks or self.document_term_matrix is None:
            return []

        # The vectorizer is already fitted on the document chunks. Transform
        # only the query so its columns use the exact same learned vocabulary.
        query_vector = self.vectorizer.transform([query])

        # Cosine similarity is (q dot d) / (||q|| * ||d||). sklearn handles
        # zero vectors by returning zero similarity rather than requiring us to
        # divide by a zero norm manually.
        similarity_scores = cosine_similarity(
            query_vector,
            self.document_term_matrix,
        ).ravel()

        ranked_indexes = sorted(
            range(len(self.chunks)),
            key=lambda index: (-float(similarity_scores[index]), index),
        )

        top_score_indexes = ranked_indexes[:5]
        logger.info(
            "Top %d TF-IDF retrieval scores for query %r: %s",
            len(top_score_indexes),
            query,
            [
                {
                    "source": self.chunks[index].source,
                    "chunk_index": self.chunks[index].index,
                    "score": round(float(similarity_scores[index]), 6),
                }
                for index in top_score_indexes
            ],
        )

        selected_indexes = ranked_indexes[:top_k]

        return [
            RetrievalResult(
                source=self.chunks[index].source,
                passage=self.chunks[index].text,
                score=float(similarity_scores[index]),
                chunk_index=self.chunks[index].index,
            )
            for index in selected_indexes
        ]


def retrieve_relevant_passages(
    query: str,
    chunks: Sequence[DocumentChunk],
    top_k: int = 3,
) -> list[RetrievalResult]:
    """Fit a temporary VSM retriever and return ranked query results.

    Use :class:`VectorSpaceRetriever` directly when several queries should be
    answered against the same document collection.
    """
    return VectorSpaceRetriever().fit(chunks).retrieve(query, top_k=top_k)
