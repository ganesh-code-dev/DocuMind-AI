"""Tests for TF-IDF vectorization and cosine-similarity retrieval."""

from unittest import TestCase

from documind_ai.models import DocumentChunk
from documind_ai.retriever import VectorSpaceRetriever, retrieve_relevant_passages


def _sample_chunks() -> list[DocumentChunk]:
    """Return processed chunks with distinct terms for ranking tests."""
    return [
        DocumentChunk(
            source="database.txt",
            text="database indexing systems",
            index=0,
        ),
        DocumentChunk(
            source="python.txt",
            text="python package installation",
            index=1,
        ),
        DocumentChunk(
            source="retrieval.txt",
            text="python package retrieval algorithm",
            index=2,
        ),
    ]


class TestVectorSpaceRetriever(TestCase):
    """Verify fitting, querying, ranking, and safe edge-case behavior."""

    def test_fit_stores_document_term_matrix(self) -> None:
        retriever = VectorSpaceRetriever().fit(_sample_chunks())

        self.assertIsNotNone(retriever.document_term_matrix)
        self.assertEqual(retriever.document_term_matrix.shape[0], 3)
        self.assertGreater(retriever.document_term_matrix.shape[1], 0)
        self.assertIn("python", retriever.vectorizer.vocabulary_)

    def test_query_is_transformed_with_fitted_vocabulary(self) -> None:
        retriever = VectorSpaceRetriever().fit(_sample_chunks())

        results = retriever.retrieve("python unseen-term", top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].source, "python.txt")
        self.assertGreater(results[0].score, 0.0)

    def test_results_are_ranked_descending_and_include_metadata(self) -> None:
        retriever = VectorSpaceRetriever().fit(_sample_chunks())

        results = retriever.retrieve("retrieval python", top_k=2)

        self.assertEqual([result.chunk_index for result in results], [2, 1])
        self.assertEqual(results[0].index, 2)
        self.assertEqual(results[0].text, "python package retrieval algorithm")
        self.assertEqual(results[0].passage, "python package retrieval algorithm")
        self.assertEqual(
            [result.score for result in results],
            sorted((result.score for result in results), reverse=True),
        )

    def test_top_k_limits_results(self) -> None:
        results = retrieve_relevant_passages("python", _sample_chunks(), top_k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_index, 1)

    def test_empty_collection_returns_no_results(self) -> None:
        retriever = VectorSpaceRetriever().fit([])

        self.assertIsNone(retriever.document_term_matrix)
        self.assertEqual(retriever.retrieve("python"), [])

    def test_empty_query_returns_no_results(self) -> None:
        retriever = VectorSpaceRetriever().fit(_sample_chunks())

        self.assertEqual(retriever.retrieve("   "), [])

    def test_zero_similarity_is_returned_safely(self) -> None:
        retriever = VectorSpaceRetriever().fit(_sample_chunks())

        results = retriever.retrieve("quantum", top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual([result.score for result in results], [0.0, 0.0])

    def test_chunks_without_terms_do_not_crash_vectorization(self) -> None:
        chunks = [
            DocumentChunk(source="a.txt", text="", index=0),
            DocumentChunk(source="b.txt", text=" ", index=1),
        ]

        retriever = VectorSpaceRetriever().fit(chunks)

        self.assertIsNone(retriever.document_term_matrix)
        self.assertEqual(retriever.retrieve("anything"), [])

    def test_non_positive_top_k_returns_no_results(self) -> None:
        retriever = VectorSpaceRetriever().fit(_sample_chunks())

        self.assertEqual(retriever.retrieve("python", top_k=0), [])
        self.assertEqual(retriever.retrieve("python", top_k=-1), [])

    def test_technical_btech_token_is_preserved_in_vectorizer_vocabulary(self) -> None:
        chunks = [
            DocumentChunk(
                source="qualification.txt",
                text="b.tech computer science engineering",
                index=0,
            ),
            DocumentChunk(source="other.txt", text="history timeline", index=1),
        ]

        retriever = VectorSpaceRetriever().fit(chunks)

        self.assertIn("b.tech", retriever.vectorizer.vocabulary_)

    def test_top_five_scores_are_logged_even_when_zero(self) -> None:
        chunks = _sample_chunks() + [
            DocumentChunk(source="four.txt", text="network security", index=3),
            DocumentChunk(source="five.txt", text="data structures", index=4),
            DocumentChunk(source="six.txt", text="operating systems", index=5),
        ]
        retriever = VectorSpaceRetriever().fit(chunks)

        with self.assertLogs("documind_ai.retriever", level="INFO") as captured:
            retriever.retrieve("quantum", top_k=3)

        log_text = "\n".join(captured.output)
        self.assertIn("Top 5 TF-IDF retrieval scores", log_text)
        self.assertIn("'score': 0.0", log_text)
