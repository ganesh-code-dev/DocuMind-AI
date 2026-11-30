"""Tests for source-aware overlapping document chunks."""

from unittest import TestCase

from documind_ai.chunker import split_into_chunks
from documind_ai.models import TextDocument


class TestChunker(TestCase):
    """Verify chunk boundaries, overlap, metadata, and validation."""

    def test_chunks_have_source_and_zero_based_indexes(self) -> None:
        document = TextDocument(
            source="lecture.txt",
            text="one two three four five six seven eight",
        )

        chunks = split_into_chunks(document, chunk_size=4, overlap=1)

        self.assertEqual(
            [chunk.text for chunk in chunks],
            ["one two three four", "four five six seven", "seven eight"],
        )
        self.assertEqual([chunk.source for chunk in chunks], ["lecture.txt"] * 3)
        self.assertEqual([chunk.index for chunk in chunks], [0, 1, 2])

    def test_plain_text_requires_and_retains_source(self) -> None:
        chunks = split_into_chunks(
            "alpha beta gamma",
            chunk_size=2,
            overlap=0,
            source="notes.txt",
        )

        self.assertEqual([chunk.text for chunk in chunks], ["alpha beta", "gamma"])
        self.assertTrue(all(chunk.source == "notes.txt" for chunk in chunks))

    def test_empty_document_returns_no_chunks(self) -> None:
        document = TextDocument(source="empty.txt", text=" \n\t ")

        self.assertEqual(split_into_chunks(document), [])

    def test_invalid_chunk_settings_raise_errors(self) -> None:
        document = TextDocument(source="notes.txt", text="one two")

        with self.assertRaises(ValueError):
            split_into_chunks(document, chunk_size=0)
        with self.assertRaises(ValueError):
            split_into_chunks(document, chunk_size=2, overlap=2)
        with self.assertRaises(ValueError):
            split_into_chunks(document, chunk_size=2, overlap=-1)
        with self.assertRaises(ValueError):
            split_into_chunks("one two", chunk_size=2)
