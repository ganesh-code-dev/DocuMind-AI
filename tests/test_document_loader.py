"""Tests for PDF and TXT document loading."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documind_ai.document_loader import (
    DocumentExtractionError,
    DocumentReadError,
    EmptyDocumentError,
    InvalidPDFError,
    UnsupportedDocumentTypeError,
    extract_pdf_text,
    extract_txt_text,
    load_document,
)


def _write_text_pdf(path: Path) -> None:
    """Create a small text-bearing PDF without adding a test-only dependency."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_reference = writer._add_object(font)  # type: ignore[attr-defined]
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): font_reference}
            )
        }
    )

    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 10 100 Td (Hello PDF) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)  # type: ignore[attr-defined]

    with path.open("wb") as file_handle:
        writer.write(file_handle)


class TestDocumentLoader(TestCase):
    """Verify supported formats and expected error handling."""

    def test_extract_txt_returns_text_and_source_filename(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "notes.txt"
            path.write_text("Document retrieval works.", encoding="utf-8")

            document = extract_txt_text(path)

            self.assertEqual(document.source, "notes.txt")
            self.assertEqual(document.text, "Document retrieval works.")

    def test_extract_pdf_returns_text_and_source_filename(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "report.pdf"
            _write_text_pdf(path)

            document = extract_pdf_text(path)

            self.assertEqual(document.source, "report.pdf")
            self.assertIn("Hello PDF", document.text)

    def test_load_document_dispatches_by_extension(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "notes.txt"
            path.write_text("Loaded by extension.", encoding="utf-8")

            document = load_document(path)

            self.assertEqual(document.source, "notes.txt")
            self.assertEqual(document.text, "Loaded by extension.")

    def test_empty_txt_raises_clear_error(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "empty.txt"
            path.write_text("   \n\t", encoding="utf-8")

            with self.assertRaises(EmptyDocumentError):
                extract_txt_text(path)

    def test_empty_pdf_raises_clear_error(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "empty.pdf"
            path.write_bytes(b"")

            with self.assertRaises(EmptyDocumentError):
                extract_pdf_text(path)

    def test_invalid_pdf_raises_clear_error(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "invalid.pdf"
            path.write_bytes(b"not a PDF")

            with self.assertRaises(InvalidPDFError):
                extract_pdf_text(path)

    def test_pdf_extraction_error_is_wrapped(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "broken.pdf"
            path.write_bytes(b"placeholder")
            page = MagicMock()
            page.extract_text.side_effect = RuntimeError("reader failure")
            reader = MagicMock()
            reader.pages = [page]

            with patch("documind_ai.document_loader.PdfReader", return_value=reader):
                with self.assertRaises(DocumentExtractionError):
                    extract_pdf_text(path)

    def test_invalid_text_encoding_is_wrapped(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "invalid.txt"
            path.write_bytes(b"\xff\xfe")

            with self.assertRaises(DocumentReadError):
                extract_txt_text(path)

    def test_unsupported_extension_raises_clear_error(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "notes.docx"
            path.write_bytes(b"placeholder")

            with self.assertRaises(UnsupportedDocumentTypeError):
                load_document(path)
