"""Load text from PDF and TXT documents.

The loader returns :class:`~documind_ai.models.TextDocument` objects so the
source filename travels with the extracted text through the rest of the
pipeline. File-like objects are supported as well as filesystem paths, which
keeps the module compatible with Streamlit's uploaded-file objects.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, TextIO, TypeAlias, Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .models import TextDocument


DocumentSource: TypeAlias = Union[str, Path, BinaryIO, TextIO]


class DocumentLoaderError(Exception):
    """Base class for expected document-loading failures."""


class EmptyDocumentError(DocumentLoaderError):
    """Raised when a file contains no readable text."""


class InvalidPDFError(DocumentLoaderError):
    """Raised when a PDF cannot be parsed as a valid PDF document."""


class DocumentReadError(DocumentLoaderError):
    """Raised when document bytes or text cannot be read."""


class DocumentExtractionError(DocumentLoaderError):
    """Raised when a valid document fails during text extraction."""


class UnsupportedDocumentTypeError(DocumentLoaderError):
    """Raised when a document extension is not supported by the loader."""


def _source_name(source: DocumentSource) -> str:
    """Return a safe filename for a path or uploaded file-like object."""
    if isinstance(source, (str, Path)):
        name = Path(source).name
    else:
        raw_name = getattr(source, "name", None)
        name = Path(str(raw_name)).name if raw_name else "uploaded_document"

    return name or "uploaded_document"


def _rewind(source: DocumentSource) -> None:
    """Move a seekable uploaded file back to its beginning when possible."""
    if isinstance(source, (str, Path)):
        return

    try:
        source.seek(0)
    except (AttributeError, OSError):
        # PdfReader or the TXT reader will provide the useful error if the
        # object cannot be read from its current position.
        return


def _path_is_empty(source: DocumentSource) -> bool:
    """Check whether a filesystem source has zero bytes."""
    if not isinstance(source, (str, Path)):
        return False

    try:
        return Path(source).stat().st_size == 0
    except FileNotFoundError as exc:
        raise DocumentReadError(f"Document not found: {Path(source)}") from exc
    except OSError as exc:
        raise DocumentReadError(f"Could not inspect document: {Path(source)}") from exc


def _source_is_empty(source: DocumentSource) -> bool:
    """Check empty paths and seekable uploaded streams before parsing."""
    if isinstance(source, (str, Path)):
        return _path_is_empty(source)

    try:
        current_position = source.tell()
        source.seek(0, 2)
        is_empty = source.tell() == 0
        source.seek(current_position)
        return is_empty
    except (AttributeError, OSError):
        return False


def _ensure_text(text: str, source_name: str) -> str:
    """Reject documents that contain no non-whitespace text."""
    if not text or not text.strip():
        raise EmptyDocumentError(
            f"Document '{source_name}' is empty or contains no extractable text."
        )
    return text.strip()


def extract_pdf_text(source: DocumentSource) -> TextDocument:
    """Extract text from every page of a PDF document.

    Args:
        source: A PDF path or a seekable binary file-like object.

    Returns:
        A text document containing the extracted text and source filename.

    Raises:
        EmptyDocumentError: If the PDF is empty or has no extractable text.
        InvalidPDFError: If PyPDF cannot parse the input as a PDF.
        DocumentReadError: If the source cannot be opened or inspected.
        DocumentExtractionError: If page text extraction fails.
    """
    source_name = _source_name(source)
    if _source_is_empty(source):
        raise EmptyDocumentError(f"Document '{source_name}' is empty.")

    _rewind(source)
    try:
        reader = PdfReader(source)
    except PdfReadError as exc:
        raise InvalidPDFError(f"Invalid PDF document '{source_name}'.") from exc
    except OSError as exc:
        raise DocumentReadError(f"Could not read PDF document '{source_name}'.") from exc
    except Exception as exc:
        raise DocumentExtractionError(
            f"Could not open PDF document '{source_name}'."
        ) from exc

    try:
        page_text = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise DocumentExtractionError(
            f"Text extraction failed for PDF document '{source_name}'."
        ) from exc

    text = _ensure_text("\n".join(page_text), source_name)
    return TextDocument(source=source_name, text=text)


def extract_txt_text(source: DocumentSource) -> TextDocument:
    """Read UTF-8 text from a TXT path or text/binary file-like object.

    Args:
        source: A TXT path or a file-like object with a ``read`` method.

    Returns:
        A text document containing the file contents and source filename.

    Raises:
        EmptyDocumentError: If the file is empty or whitespace-only.
        DocumentReadError: If the file cannot be read or decoded as UTF-8.
    """
    source_name = _source_name(source)

    try:
        _rewind(source)
        if isinstance(source, (str, Path)):
            text = Path(source).read_text(encoding="utf-8-sig")
        else:
            raw_text = source.read()
            if isinstance(raw_text, bytes):
                text = raw_text.decode("utf-8-sig")
            elif isinstance(raw_text, str):
                text = raw_text
            else:
                raise TypeError("document source did not return text or bytes")
    except UnicodeDecodeError as exc:
        raise DocumentReadError(
            f"TXT document '{source_name}' is not valid UTF-8 text."
        ) from exc
    except (OSError, TypeError, ValueError) as exc:
        raise DocumentReadError(f"Could not read TXT document '{source_name}'.") from exc

    text = _ensure_text(text, source_name)
    return TextDocument(source=source_name, text=text)


def load_document(source: DocumentSource) -> TextDocument:
    """Load a supported PDF or TXT document based on its filename extension."""
    source_name = _source_name(source)
    suffix = Path(source_name).suffix.lower()

    if suffix == ".pdf":
        return extract_pdf_text(source)
    if suffix == ".txt":
        return extract_txt_text(source)

    raise UnsupportedDocumentTypeError(
        f"Unsupported document type '{suffix or 'unknown'}' for '{source_name}'. "
        "Only PDF and TXT files are supported."
    )
