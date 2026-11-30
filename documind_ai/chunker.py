"""Split extracted documents into overlapping searchable passages."""

from __future__ import annotations

from .models import DocumentChunk, TextDocument


def _as_document(
    document: TextDocument | str,
    source: str | None,
) -> TextDocument:
    """Convert supported input forms into a source-aware text document."""
    if isinstance(document, TextDocument):
        if source is not None and source != document.source:
            raise ValueError("source does not match the TextDocument source")
        return document

    if isinstance(document, str):
        if not source or not source.strip():
            raise ValueError("source is required when chunking a plain string")
        return TextDocument(source=source.strip(), text=document)

    raise TypeError("document must be a TextDocument or string")


def split_into_chunks(
    document: TextDocument | str,
    chunk_size: int = 500,
    overlap: int = 50,
    *,
    source: str | None = None,
) -> list[DocumentChunk]:
    """Split a document into overlapping word-based chunks.

    Args:
        document: A source-aware ``TextDocument`` or raw text.
        chunk_size: Maximum number of whitespace-separated words per chunk.
        overlap: Number of words repeated between neighboring chunks.
        source: Source filename required when ``document`` is raw text.

    Returns:
        Chunks with the original source filename and zero-based chunk index.

    Raises:
        TypeError: If the document or numeric settings have the wrong type.
        ValueError: If chunk size, overlap, or source settings are invalid.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise TypeError("overlap must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text_document = _as_document(document, source)
    if not text_document.source.strip():
        raise ValueError("document source cannot be empty")

    words = text_document.text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[DocumentChunk] = []

    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))
        chunks.append(
            DocumentChunk(
                source=text_document.source,
                text=" ".join(words[start:end]),
                index=len(chunks),
            )
        )
        if end == len(words):
            break

    return chunks
