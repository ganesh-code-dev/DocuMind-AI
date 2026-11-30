"""Basic tests that verify the initial project scaffold."""

import unittest

import documind_ai
from documind_ai.models import DocumentChunk, RetrievalResult, TextDocument


class TestScaffold(unittest.TestCase):
    """Verify package metadata and the initial data model boundaries."""

    def test_package_has_version(self) -> None:
        self.assertEqual(documind_ai.__version__, "0.1.0")

    def test_data_models_store_expected_values(self) -> None:
        document = TextDocument(source="notes.txt", text="A short document.")
        chunk = DocumentChunk(source=document.source, text=document.text, index=0)
        result = RetrievalResult(source=chunk.source, passage=chunk.text, score=1.0)

        self.assertEqual(result.source, "notes.txt")
        self.assertEqual(result.passage, "A short document.")
        self.assertEqual(result.score, 1.0)


if __name__ == "__main__":
    unittest.main()
