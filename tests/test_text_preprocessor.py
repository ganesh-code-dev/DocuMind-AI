"""Tests for text normalization, tokenization, and stop-word removal."""

from unittest import TestCase

from documind_ai.text_preprocessor import (
    normalize_text,
    preprocess_text,
    remove_stop_words,
    tokenize_text,
)


class TestTextPreprocessor(TestCase):
    """Verify predictable preprocessing without damaging technical terms."""

    def test_normalize_text_collapses_whitespace_and_lowercases(self) -> None:
        self.assertEqual(
            normalize_text("  TF-IDF\n\tRetrieval   Agent  "),
            "tf-idf retrieval agent",
        )

    def test_tokenizer_preserves_common_technical_terms(self) -> None:
        tokens = tokenize_text("TF-IDF, scikit-learn, numpy.ndarray, C++, Python3.")

        self.assertIn("tf-idf", tokens)
        self.assertIn("scikit-learn", tokens)
        self.assertIn("numpy.ndarray", tokens)
        self.assertIn("c++", tokens)
        self.assertIn("python3", tokens)

    def test_remove_stop_words_keeps_non_stop_words(self) -> None:
        tokens = ["the", "tf-idf", "model", "is", "useful"]

        filtered = remove_stop_words(tokens, stop_words={"the", "is"})

        self.assertEqual(filtered, ["tf-idf", "model", "useful"])

    def test_preprocess_text_combines_pipeline_steps(self) -> None:
        result = preprocess_text(
            "  The TF-IDF\nmodel is useful.  ",
            stop_words={"the", "is"},
        )

        self.assertEqual(result, "tf-idf model useful")

    def test_empty_text_returns_empty_result(self) -> None:
        self.assertEqual(preprocess_text("   ", stop_words={"the"}), "")

    def test_candidate_qualification_terms_survive_question_preprocessing(self) -> None:
        processed = preprocess_text(
            "What is the candidate's educational qualification? "
            "B.Tech in Computer Science and Engineering."
        )
        tokens = processed.split()

        self.assertEqual(
            tokens,
            [
                "candidate",
                "educational",
                "qualification",
                "b.tech",
                "computer",
                "science",
                "engineering",
            ],
        )
